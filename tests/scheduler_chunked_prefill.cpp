// Fast CPU CTest for non-blocking chunked prefill interleaving in tqserve::Scheduler.
#include "engine/registry.hpp"
#include "tools/serve/scheduler.hpp"
#include "src/core/prefill_observer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

#ifdef TQLLM_NEED_BUILTIN_ENGINES_STUB
namespace tqllm {
void register_builtin_engines() {}
}
#endif

namespace {

constexpr uint32_t kMockVocab = 27;
constexpr uint32_t kMockEos = 26;

struct GgufWriter {
    std::string body;
    uint64_t n = 0;
    template <class T> static void put(std::string & s, T v) { s.append(reinterpret_cast<const char *>(&v), sizeof(v)); }
    static void str(std::string & s, const std::string & x) { put<uint64_t>(s, x.size()); s += x; }
    void kv_str(const std::string & k, const std::string & v) { str(body, k); put<uint32_t>(body, 8); str(body, v); ++n; }
    void kv_u32(const std::string & k, uint32_t v) { str(body, k); put<uint32_t>(body, 4); put<uint32_t>(body, v); ++n; }
    void kv_strs(const std::string & k, const std::vector<std::string> & v) {
        str(body, k); put<uint32_t>(body, 9); put<uint32_t>(body, 8); put<uint64_t>(body, v.size());
        for (const auto & x : v) str(body, x);
        ++n;
    }
    void kv_i32s(const std::string & k, const std::vector<int32_t> & v) {
        str(body, k); put<uint32_t>(body, 9); put<uint32_t>(body, 5); put<uint64_t>(body, v.size());
        for (auto x : v) put<int32_t>(body, x);
        ++n;
    }
    void write(const std::string & path) const {
        std::string h = "GGUF"; put<uint32_t>(h, 3); put<uint64_t>(h, 0); put<uint64_t>(h, n);
        std::ofstream(path, std::ios::binary) << h << body;
    }
};

std::string create_mock_tokenizer_gguf(const std::string & dir) {
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    for (int i = 0; i < 26; ++i) {
        tokens.push_back(std::string(1, char('a' + i)));
        types.push_back(1);
    }
    tokens.push_back("<|im_end|>");
    types.push_back(3);
    GgufWriter w;
    w.kv_str("general.architecture", "qwen35");
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str("tokenizer.ggml.pre", "qwen35");
    w.kv_strs("tokenizer.ggml.tokens", tokens);
    w.kv_i32s("tokenizer.ggml.token_type", types);
    w.kv_strs("tokenizer.ggml.merges", {});
    w.kv_u32("tokenizer.ggml.eos_token_id", kMockEos);
    const std::string path = dir + "/mock_sched.gguf";
    w.write(path);
    return path;
}

struct MockConfig {
    bool chunked_enabled = true;
    int chunk_sz = 4;
    int slots = 2;
    int constraint_slot = -1;  // this slot's grammar fails in its second batched step
    int finish_fails = 0;  // the next calls of spec_finish throw
    uint32_t forecast = 0;       // prefix_reuse
    uint32_t forecast_later = 0;  // prefix_reuse after the first `forecast_calls` questions
    int forecast_calls = 1 << 30;
    int64_t really_reused = -1;  // prompt_reused once a prompt is begun (-1: the engine does not report it)

    std::mutex mu;
    std::condition_variable cv;
    int oom_slot = -1;
    int oom_chunk = -1;
    int oom_fired = 0;

    std::function<void(const std::vector<uint32_t> & prompt, int others)> on_prefill_begin;  // others: slots still writing
    std::function<void(int slot, int chunk_idx)> on_prefill_chunk;
    std::function<void(int slot)> on_decode_step;
    std::function<void(int slot)> on_abort;
    std::function<void(int slot)> on_select;
    uint32_t forced_first_tok = UINT32_MAX;

    int abort_count[4] = {};
    int first_hook_calls = 0;
    std::atomic<bool> hold_decode{false};
    std::atomic<int> export_calls{0};
    std::atomic<bool> export_saw_busy_slot{false};
    std::vector<std::string> events;
    std::vector<int> continuations;
};

static MockConfig * g_cfg = nullptr;

class MockChunkEngine final : public tqllm::Engine, public tqllm::Readouts, public tqllm::ChunkedPrefill, public tqllm::MongrelKvInjector {
public:
    explicit MockChunkEngine(MockConfig & cfg) : cfg_(cfg), slot_(size_t(cfg.slots)) {}

    bool incremental() const override { return true; }
    uint32_t prefix_reuse(int, const std::vector<uint32_t> &) const override { return cfg_.forecast_calls-- > 0 ? cfg_.forecast : cfg_.forecast_later; }
    int64_t prompt_reused() const override { return begun_ ? cfg_.really_reused : -1; }
    tqllm::ChunkedPrefill * chunked_prefill() override { return cfg_.chunked_enabled ? this : nullptr; }
    tqllm::MongrelKvInjector * mongrel_kv_injector() override { return this; }
    std::string inject_mongrel_kv(int, const tqllm::MongrelKvVerifiedPage &) override { return {}; }
    void clear_mongrel_kv(int) noexcept override {}
    std::string export_mongrel_kv(int slot, const std::vector<uint32_t> & tokens,
                                  const tqllm::MongrelKvExportOptions &, std::vector<uint8_t> & out_bytes) override {
        if (slot < 0 || slot >= int(slot_.size())) return "invalid slot";
        for (const auto & st : slot_) {
            if (st.pf_active || !st.done) {
                cfg_.export_saw_busy_slot.store(true, std::memory_order_relaxed);
                return "export ran while a slot was active";
            }
        }
        cfg_.export_calls.fetch_add(1, std::memory_order_relaxed);
        out_bytes.assign(tokens.size(), 0x42u);
        return {};
    }
    int slots() const override { return cfg_.slots; }
    void select_slot(int s) override { cur_ = s; if (cfg_.on_select) cfg_.on_select(s); }
    void set_continuation(int phase) override {
        std::lock_guard<std::mutex> lk(cfg_.mu);
        cfg_.continuations.push_back(phase);
    }
    void set_first_token_hook(std::function<void()> h) override { hook_ = std::move(h); }

    tqllm::Readouts * readouts() override { return this; }
    bool set_readouts(const std::vector<uint32_t> & pos, const std::vector<std::vector<uint32_t>> & ids) override {
        auto & st = slot_[size_t(cur_)];
        st.r_pos = pos;
        st.r_ids = ids;
        st.r_lp.clear();
        return true;
    }

    bool readout_logprobs(std::vector<std::vector<double>> & out) override {
        out = slot_[size_t(cur_)].r_lp;
        return true;
    }

    bool first_logits(std::vector<float> & out) const override {
        out = slot_[size_t(cur_)].first_lg;
        return !out.empty();
    }

    void spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int drafts) override {
        spec_prefill_begin(prompt, count, drafts);
        while (spec_prefill_step()) {}
    }

    void spec_prefill_begin(const std::vector<uint32_t> & prompt, uint32_t count, int) override {
        if (cfg_.on_prefill_begin) {
            int others = 0;
            for (int s = 0; s < int(slot_.size()); ++s) others += s != cur_ && !slot_[size_t(s)].done;
            cfg_.on_prefill_begin(prompt, others);
        }
        auto & st = slot_[size_t(cur_)];
        begun_ = true;
        st.prompt = prompt;
        st.out.clear();
        st.count = count;
        st.done = true;
        st.pf_offset = 0;
        st.pf_chunks = 0;
        st.pf_active = true;
        st.first_lg.clear();
        st.r_lp.clear();
    }

    bool spec_prefill_step() override {
        auto & st = slot_[size_t(cur_)];
        if (!st.pf_active) return false;
        const size_t n = std::min(size_t(cfg_.chunk_sz), st.prompt.size() - st.pf_offset);
        ++st.pf_chunks;
        {
            std::lock_guard<std::mutex> lk(cfg_.mu);
            cfg_.events.push_back("P" + std::to_string(cur_));
            if (cfg_.oom_slot == cur_ && cfg_.oom_chunk == st.pf_chunks) {
                cfg_.oom_slot = -1;
                cfg_.oom_chunk = -1;
                ++cfg_.oom_fired;
                throw std::runtime_error("out of memory: injected prefill chunk failure");
            }
        }
        if (cfg_.on_prefill_chunk) cfg_.on_prefill_chunk(cur_, st.pf_chunks);
        st.pf_offset += n;
        if (tqllm::prefill_observer) {
            tqllm::prefill_observer(uint32_t(st.pf_offset), uint32_t(st.prompt.size()), 0);
        }
        if (st.pf_offset < st.prompt.size()) return true;

        // Prefill completed: compute deterministic logits, readouts, and first token.
        uint32_t seed = 17;
        for (uint32_t x : st.prompt) seed = seed * 31u + x + 1u;
        st.first_lg.resize(kMockVocab);
        for (uint32_t v = 0; v < kMockVocab; ++v) {
            st.first_lg[v] = float((int((seed + v * 7u) % 29u)) - 14) * 0.25f;
        }
        st.r_lp.clear();
        for (size_t i = 0; i < st.r_pos.size(); ++i) {
            std::vector<double> row;
            for (uint32_t id : st.r_ids[i]) {
                row.push_back(-0.5 - 0.1 * double((st.r_pos[i] + id) % 7));
            }
            st.r_lp.push_back(std::move(row));
        }
        st.tok = (cfg_.forced_first_tok != UINT32_MAX) ? cfg_.forced_first_tok : uint32_t(seed % 26u);
        st.done = (st.count == 0);
        if (!st.done) st.out.push_back(st.tok);
        if (hook_) {
            std::lock_guard<std::mutex> lk(cfg_.mu);
            ++cfg_.first_hook_calls;
        }
        if (hook_) hook_();
        st.pf_active = false;
        return false;
    }

    bool spec_advance() override {
        auto & st = slot_[size_t(cur_)];
        if (st.pf_active) throw std::runtime_error("spec_advance called on prefilling slot");
        if (st.done || st.out.size() >= st.count) {
            st.done = true;
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(cfg_.mu);
            cfg_.events.push_back("D" + std::to_string(cur_));
        }
        if (cfg_.on_decode_step) cfg_.on_decode_step(cur_);
        if (cfg_.hold_decode.load(std::memory_order_acquire)) {
            std::this_thread::yield();
            return true;
        }
        st.tok = (st.tok + 1u) % 26u;
        st.out.push_back(st.tok);
        if (st.out.size() >= st.count) {
            st.done = true;
            return false;
        }
        return true;
    }

    void spec_step(const int * ids, int n, bool * done) override {
        std::string ev = "B";
        for (int i = 0; i < n; ++i) {
            auto & st = slot_[size_t(ids[i])];
            if (st.pf_active) throw std::runtime_error("spec_step called on prefilling slot");
            ev += std::to_string(ids[i]);
            if (st.done || st.out.size() >= st.count) {
                st.done = true;
                done[i] = true;
                continue;
            }
            st.tok = (st.tok + 1u) % 26u;
            st.out.push_back(st.tok);
            st.done = (st.out.size() >= st.count) || (ids[i] == cfg_.constraint_slot && st.out.size() >= 2);
            done[i] = st.done;
        }
        {
            std::lock_guard<std::mutex> lk(cfg_.mu);
            cfg_.events.push_back(ev);
        }
        for (int i = 0; i < n; ++i) {
            if (cfg_.on_decode_step) cfg_.on_decode_step(ids[i]);
        }
    }

    void spec_abort(int s) override {
        if (s >= 0 && s < int(slot_.size())) slot_[size_t(s)] = SlotState{};
        if (cfg_.on_abort) cfg_.on_abort(s);
        std::lock_guard<std::mutex> lk(cfg_.mu);
        if (s >= 0 && s < 4) ++cfg_.abort_count[s];
    }

    std::vector<uint32_t> spec_finish(uint64_t * stats) override {
        auto & st = slot_[size_t(cur_)];
        if (st.pf_active) throw std::runtime_error("spec_finish called while prefilling");
        if (cur_ == cfg_.constraint_slot) { cfg_.constraint_slot = -1; throw tqllm::ConstraintError("the grammar allows no token here"); }
        if (cfg_.finish_fails > 0) { --cfg_.finish_fails; throw std::runtime_error("out of memory: mock finish"); }
        if (stats) {
            stats[0] = st.out.size();
            stats[1] = 0;
            stats[2] = 0;
            stats[3] = 100;
            stats[4] = 100;
        }
        while (!st.done && st.out.size() < st.count) {  // as the engines do: an unfinished answer decodes on to max_tokens
            st.tok = (st.tok + 1u) % 26u;
            st.out.push_back(st.tok);
        }
        st.done = true;
        return std::move(st.out);
    }
    void spec_stop() override {  // the answer ends at the tokens it has
        auto & st = slot_[size_t(cur_)];
        st.count = uint32_t(st.out.size());
    }

    const std::vector<uint32_t> & spec_tokens(int s) const override { return slot_[size_t(s)].out; }
    void synchronize() override {}
    uint32_t layers() const override { return 1; }
    uint32_t hidden() const override { return 64; }
    uint32_t vocab() const override { return kMockVocab; }
    uint32_t eos() const override { return kMockEos; }
    uint32_t context() const override { return 1024; }

private:
    struct SlotState {
        std::vector<uint32_t> prompt, out;
        uint32_t count = 0, tok = 0;
        bool done = true, pf_active = false;
        size_t pf_offset = 0;
        int pf_chunks = 0;
        std::vector<float> first_lg;
        std::vector<uint32_t> r_pos;
        std::vector<std::vector<uint32_t>> r_ids;
        std::vector<std::vector<double>> r_lp;
    };

    MockConfig & cfg_;
    int cur_ = 0;
    bool begun_ = false;
    std::vector<SlotState> slot_;
    std::function<void()> hook_;
};

std::vector<uint32_t> make_prompt(size_t n, uint32_t seed) {
    std::vector<uint32_t> p(n);
    for (size_t i = 0; i < n; ++i) p[i] = uint32_t((seed + i * 3u) % 26u);
    return p;
}

}  // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() / ("tqllm_sched_chunk_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    tqllm::Tokenizer tok;
    tok.load(create_mock_tokenizer_gguf(dir.string()));
    tqserve::serve_options().think_open.clear();

    tqllm::register_engine({"test-scheduler-chunked-prefill",
        [](const std::filesystem::path & p) { return p == "scheduler-chunked.fixture"; },
        [](const std::string &, const std::string &, uint32_t, int, const tqllm::EngineOptions &) -> std::unique_ptr<tqllm::Engine> {
            return std::make_unique<MockChunkEngine>(*g_cfg);
        }});

    int fail = 0;
    auto check = [&](bool ok, const char * msg) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            ++fail;
        }
    };

    // Test 1: Slot 0 decoding while Slot 1 submits an 8-chunk prefill.
    {
        MockConfig cfg;
        cfg.chunked_enabled = true;
        cfg.chunk_sz = 4;
        cfg.slots = 2;
        g_cfg = &cfg;

        std::promise<void> slot0_decoding, slot1_admitted;
        std::shared_future<void> slot1_ready = slot1_admitted.get_future();
        std::atomic<int> s0_steps{0};
        cfg.on_decode_step = [&](int s) {
            if (s == 0 && s0_steps.fetch_add(1) == 0) {
                slot0_decoding.set_value();
                slot1_ready.wait();  // hold Slot 0 decode loop briefly until Slot 1 is queued
            }
        };

        tqllm::Model model("scheduler-chunked.fixture", "", 1024, 2);
        tqserve::Scheduler sched(tok, model, 1024);

        tqserve::ChatRequest req0, req1;
        req0.chat = false;
        req0.prompt_ids = make_prompt(4, 1);  // 1 chunk
        req0.max_tokens = 20;
        req0.return_token_ids = true;

        tqserve::Monitor mon(tqserve::Monitor::Info{});
        req1.chat = false;
        req1.prompt_ids = make_prompt(32, 5);  // 8 chunks (32 / 4)
        req1.max_tokens = 4;
        req1.return_token_ids = true;
        req1.observation = mon.begin();

        auto f0 = std::async(std::launch::async, [&] { return sched.submit(req0); });
        slot0_decoding.get_future().wait();
        auto f1 = std::async(std::launch::async, [&] { return sched.submit(req1); });
        // Give submit() a tiny moment to enqueue before releasing Slot 0's gate.
        while (sched.status_json().find("\"queued\":0") != std::string::npos &&
               sched.status_json().find("\"busy\":2") == std::string::npos) {
            std::this_thread::yield();
        }
        slot1_admitted.set_value();

        const auto r0 = f0.get();
        const auto r1 = f1.get();
        check(r0.error.empty() && r0.token_ids.size() == 20, "test 1: slot 0 finished with 20 tokens");
        check(r1.error.empty() && r1.token_ids.size() == 4, "test 1: slot 1 finished with 4 tokens");

        // Analyze event sequence between first P1 and last P1.
        int first_p1 = -1, last_p1 = -1;
        for (int i = 0; i < int(cfg.events.size()); ++i) {
            if (cfg.events[size_t(i)] == "P1") {
                if (first_p1 < 0) first_p1 = i;
                last_p1 = i;
            }
        }
        int p1_count = 0, decode_between = 0, run_p1 = 0, max_run_p1 = 0;
        for (int i = first_p1; i <= last_p1 && first_p1 >= 0; ++i) {
            const auto & ev = cfg.events[size_t(i)];
            if (ev == "P1") {
                ++p1_count;
                ++run_p1;
                max_run_p1 = std::max(max_run_p1, run_p1);
            } else if (ev.find('0') != std::string::npos) {
                ++decode_between;
                run_p1 = 0;
            }
        }
        check(p1_count == 8, "test 1: slot 1 ran 8 prefill chunks");
        check(max_run_p1 == 1, "test 1: max decode stall == 1 prefill chunk");
        check(decode_between >= 7, "test 1: slot 0 executed >= 7 decode steps during slot 1 prefill");
        const std::string snap = mon.snapshot();
        check(snap.find("\"prefill_processed_tokens\":32") != std::string::npos, "test 1: PrefillObservation recorded full progress");
    }

    // Test 2: Monolithic spec_begin vs chunked spec_prefill_begin/spec_prefill_step parity.
    {
        auto run_case = [&](bool chunked, std::vector<std::vector<uint32_t>> & stream_seqs, int & hooks) {
            MockConfig cfg;
            cfg.chunked_enabled = chunked;
            cfg.chunk_sz = 4;
            cfg.slots = 2;
            g_cfg = &cfg;

            tqllm::Model model("scheduler-chunked.fixture", "", 1024, 2);
            tqserve::Scheduler sched(tok, model, 1024);

            tqserve::ChatRequest req;
            req.chat = false;
            req.prompt_ids = make_prompt(24, 9);  // 6 chunks
            req.max_tokens = 6;
            req.top_logprobs = 4;
            req.readouts = {{2, {0, 1, 2}}, {7, {3, 4}}};
            req.return_token_ids = true;
            req.stream = true;
            auto res = sched.submit_stream(req, [&](const std::vector<uint32_t> & ids) {
                if (!ids.empty()) stream_seqs.push_back(ids);
                return true;
            });
            hooks = cfg.first_hook_calls;
            return res;
        };

        std::vector<std::vector<uint32_t>> s_mono, s_chunk, s_interleaved;
        int h_mono = 0, h_chunk = 0, h_interleaved = 0;
        const auto r_mono = run_case(false, s_mono, h_mono);
        const auto r_chunk = run_case(true, s_chunk, h_chunk);
        // Also run parity with Slot 0 actively decoding alongside Slot 1's 6-chunk prefill.
        tqserve::DecodeResult r_interleaved;
        {
            MockConfig cfg;
            cfg.chunked_enabled = true;
            cfg.chunk_sz = 4;
            cfg.slots = 2;
            g_cfg = &cfg;

            std::promise<void> slot0_decoding, slot1_queued;
            std::shared_future<void> slot1_ready = slot1_queued.get_future();
            std::atomic<int> s0_steps{0};
            cfg.on_decode_step = [&](int s) {
                if (s == 0 && s0_steps.fetch_add(1) == 0) {
                    slot0_decoding.set_value();
                    slot1_ready.wait();
                }
            };

            tqllm::Model model("scheduler-chunked.fixture", "", 1024, 2);
            tqserve::Scheduler sched(tok, model, 1024);

            tqserve::ChatRequest req0, req1;
            req0.chat = false;
            req0.prompt_ids = make_prompt(4, 1);
            req0.max_tokens = 14;
            req0.return_token_ids = true;

            req1.chat = false;
            req1.prompt_ids = make_prompt(24, 9);
            req1.max_tokens = 6;
            req1.top_logprobs = 4;
            req1.readouts = {{2, {0, 1, 2}}, {7, {3, 4}}};
            req1.return_token_ids = true;
            req1.stream = true;

            auto f0 = std::async(std::launch::async, [&] { return sched.submit(req0); });
            slot0_decoding.get_future().wait();
            auto f1 = std::async(std::launch::async, [&] {
                return sched.submit_stream(req1, [&](const std::vector<uint32_t> & ids) {
                    if (!ids.empty()) s_interleaved.push_back(ids);
                    return true;
                });
            });
            while (sched.status_json().find("\"queued\":0") != std::string::npos &&
                   sched.status_json().find("\"busy\":2") == std::string::npos) {
                std::this_thread::yield();
            }
            slot1_queued.set_value();
            const auto r0 = f0.get();
            r_interleaved = f1.get();
            h_interleaved = cfg.first_hook_calls;
            check(r0.error.empty(), "test 2: background slot 0 succeeded");
        }
        auto is_monotonic_prefix_stream = [](const std::vector<std::vector<uint32_t>> & seqs, const std::vector<uint32_t> & full) {
            size_t prev = 0;
            for (const auto & v : seqs) {
                if (v.size() <= prev || v.size() > full.size()) return false;
                if (!std::equal(v.begin(), v.end(), full.begin())) return false;
                prev = v.size();
            }
            return true;
        };
        check(r_mono.error.empty() && r_chunk.error.empty() && r_interleaved.error.empty(), "test 2: all modes succeeded");
        check(h_mono == 1 && h_chunk == 1 && h_interleaved == 1, "test 2: first_token_hook fired once in all modes");
        check(r_mono.token_ids == r_chunk.token_ids && r_mono.token_ids == r_interleaved.token_ids, "test 2: generated token_ids identical");
        check(is_monotonic_prefix_stream(s_mono, r_mono.token_ids) &&
              is_monotonic_prefix_stream(s_chunk, r_chunk.token_ids) &&
              is_monotonic_prefix_stream(s_interleaved, r_interleaved.token_ids),
              "test 2: streamed token sequences monotonically reach identical final tokens");
        check(r_mono.first.ok && r_chunk.first.ok && r_interleaved.first.ok &&
              r_mono.first.chosen.id == r_chunk.first.chosen.id &&
              r_mono.first.chosen.id == r_interleaved.first.chosen.id &&
              r_mono.first.top.size() == r_chunk.first.top.size() &&
              r_mono.first.top.size() == r_interleaved.first.top.size(), "test 2: top_logprobs identical");
        check(r_mono.readout_lp == r_chunk.readout_lp && r_mono.readout_lp == r_interleaved.readout_lp &&
              r_mono.readout_lp.size() == 2, "test 2: readouts identical");
        // Direct Model::spec_begin vs Model::spec_prefill_begin/spec_prefill_step parity (exact first_token_hook + spec_tokens).
        {
            const auto prompt = make_prompt(24, 9);
            auto run_direct = [&](bool use_chunked, std::vector<uint32_t> & hook_tokens, std::vector<uint32_t> & first_tokens) {
                MockConfig cfg;
                cfg.chunked_enabled = use_chunked;
                cfg.chunk_sz = 4;
                cfg.slots = 1;
                g_cfg = &cfg;
                tqllm::Model m("scheduler-chunked.fixture", "", 1024, 1);
                m.select_slot(0);
                m.set_first_token_hook([&] { hook_tokens = m.spec_tokens(0); });
                m.set_readouts({2, 7}, {{0, 1, 2}, {3, 4}});
                if (!use_chunked) {
                    m.spec_begin(prompt, 6, 0);
                } else {
                    m.spec_prefill_begin(prompt, 6, 0);
                    while (m.spec_prefill_step()) {}
                }
                first_tokens = m.spec_tokens(0);
                std::vector<float> lg;
                m.first_logits(lg);
                std::vector<std::vector<double>> ro;
                m.readout_logprobs(ro);
                while (m.spec_advance()) {}
                return std::tuple{m.spec_finish(nullptr), lg, ro};
            };
            std::vector<uint32_t> hk_a, hk_b, ft_a, ft_b;
            const auto [out_a, lg_a, ro_a] = run_direct(false, hk_a, ft_a);
            const auto [out_b, lg_b, ro_b] = run_direct(true, hk_b, ft_b);
            check(!hk_a.empty() && hk_a == hk_b && ft_a == ft_b, "test 2: direct first_token_hook and spec_tokens identical");
            check(out_a == out_b && lg_a == lg_b && ro_a == ro_b, "test 2: direct spec_finish, logits, and readouts identical");
        }
        // An engine without the optional abilities: Model answers for them, and a prompt in pieces is read at once.
        {
            MockConfig cfg;
            cfg.chunked_enabled = false;
            cfg.chunk_sz = 4;
            cfg.slots = 1;
            g_cfg = &cfg;
            tqllm::Model m("scheduler-chunked.fixture", "", 1024, 1);
            m.spec_prefill_begin(make_prompt(24, 9), 6, 0);
            check(!m.has_chunked_prefill() && !m.spec_prefill_step() && m.spec_tokens(0).size() == 1,
                  "test 2: without the ability spec_prefill_begin reads the whole prompt");
            m.set_lora({0.f, 0.f});
            bool refused = false;
            try { m.set_lora({0.f, 1.f}); } catch (const std::runtime_error &) { refused = true; }
            tqllm::WeightView view;
            check(m.lora_count() == 0 && refused && !m.weight_view("token_embd.weight", view),
                  "test 2: without adapters only zero scales are accepted, and no weight is shown");
        }
    }

    // Test 3a: Mid-prefill client cancel cleanly aborts Slot 1 without affecting Slot 0.
    {
        MockConfig cfg;
        cfg.chunked_enabled = true;
        cfg.chunk_sz = 4;
        cfg.slots = 2;
        g_cfg = &cfg;

        std::promise<void> slot0_decoding, slot1_queued, cancel_requested;
        std::shared_future<void> slot1_ready = slot1_queued.get_future();
        std::shared_future<void> cancel_ready = cancel_requested.get_future();
        std::atomic<int> s0_steps{0};
        cfg.on_decode_step = [&](int s) {
            if (s == 0 && s0_steps.fetch_add(1) == 0) {
                slot0_decoding.set_value();
                slot1_ready.wait();
            }
        };
        std::atomic<int> s1_chunks{0};
        cfg.on_prefill_chunk = [&](int s, int c) {
            if (s == 1) {
                s1_chunks = c;
                if (c == 2) {
                    cancel_ready.wait();  // wait for stream thread to process chunk 1 publish and return false
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));  // allow submit_stream to mark job->cancel = true
                }
            }
        };

        tqllm::Model model("scheduler-chunked.fixture", "", 1024, 2);
        tqserve::Scheduler sched(tok, model, 1024);

        tqserve::ChatRequest req0, req1;
        req0.chat = false;
        req0.prompt_ids = make_prompt(4, 3);
        req0.max_tokens = 15;
        req0.return_token_ids = true;

        req1.chat = false;
        req1.prompt_ids = make_prompt(32, 7);  // 8 chunks
        req1.max_tokens = 5;
        req1.stream = true;

        auto f0 = std::async(std::launch::async, [&] { return sched.submit(req0); });
        slot0_decoding.get_future().wait();

        std::atomic<bool> cancel_sent{false};
        auto f1 = std::async(std::launch::async, [&] {
            return sched.submit_stream(req1, [&](const std::vector<uint32_t> &) {
                if (!cancel_sent.exchange(true)) cancel_requested.set_value();
                return false;
            });
        });
        while (sched.status_json().find("\"queued\":0") != std::string::npos &&
               sched.status_json().find("\"busy\":2") == std::string::npos) {
            std::this_thread::yield();
        }
        slot1_queued.set_value();

        const auto r0 = f0.get();
        const auto r1 = f1.get();
        (void) r1;
        check(r0.error.empty() && r0.token_ids.size() == 15, "test 3a: slot 0 unaffected by slot 1 cancel");
        check(cfg.abort_count[0] == 0 && cfg.abort_count[1] == 1, "test 3a: spec_abort called cleanly on slot 1 only");
        check(s1_chunks < 8, "test 3a: slot 1 cancelled mid-prefill before chunk 8");
    }

    // Test 3b: Mid-prefill OOM requeues Slot 1 cleanly without aborting Slot 0.
    {
        MockConfig cfg;
        cfg.chunked_enabled = true;
        cfg.chunk_sz = 4;
        cfg.slots = 2;
        cfg.oom_slot = 1;
        cfg.oom_chunk = 3;
        g_cfg = &cfg;

        std::promise<void> slot0_decoding, slot1_queued;
        std::shared_future<void> slot1_ready = slot1_queued.get_future();
        std::atomic<int> s0_steps{0};
        cfg.on_decode_step = [&](int s) {
            if (s == 0 && s0_steps.fetch_add(1) == 0) {
                slot0_decoding.set_value();
                slot1_ready.wait();
            }
        };

        tqllm::Model model("scheduler-chunked.fixture", "", 1024, 2);
        tqserve::Scheduler sched(tok, model, 1024);

        tqserve::ChatRequest req0, req1;
        req0.chat = false;
        req0.prompt_ids = make_prompt(4, 1);
        req0.max_tokens = 12;
        req0.return_token_ids = true;

        req1.chat = false;
        req1.prompt_ids = make_prompt(32, 11);
        req1.max_tokens = 4;
        req1.return_token_ids = true;

        auto f0 = std::async(std::launch::async, [&] { return sched.submit(req0); });
        slot0_decoding.get_future().wait();
        auto f1 = std::async(std::launch::async, [&] { return sched.submit(req1); });
        while (sched.status_json().find("\"queued\":0") != std::string::npos &&
               sched.status_json().find("\"busy\":2") == std::string::npos) {
            std::this_thread::yield();
        }
        slot1_queued.set_value();

        const auto r0 = f0.get();
        const auto r1 = f1.get();
        check(r0.error.empty() && r0.token_ids.size() == 12, "test 3b: slot 0 unaffected by slot 1 OOM");
        check(r1.error.empty() && r1.token_ids.size() == 4, "test 3b: slot 1 requeued and completed cleanly");
        check(cfg.oom_fired == 1, "test 3b: OOM fired once and recovered on retry");
        check(cfg.abort_count[0] == 0 && cfg.abort_count[1] == 1, "test 3b: abort_slot called on slot 1 OOM only");
    }

    // Test 4: Solo prompt (no active decode slots) completes prefill with zero extra loop wait.
    {
        MockConfig cfg;
        cfg.chunked_enabled = true;
        cfg.chunk_sz = 4;
        cfg.slots = 2;
        g_cfg = &cfg;

        tqllm::Model model("scheduler-chunked.fixture", "", 1024, 2);
        tqserve::Scheduler sched(tok, model, 1024);

        tqserve::ChatRequest req;
        req.chat = false;
        req.prompt_ids = make_prompt(32, 13);  // 8 chunks
        req.max_tokens = 5;
        req.return_token_ids = true;

        const auto r = sched.submit(req);
        check(r.error.empty() && r.token_ids.size() == 5, "test 4: solo prompt finished with 5 tokens");
        int p0 = 0;
        for (const auto & ev : cfg.events) {
            if (ev == "P0") ++p0;
            else break;
        }
        check(p0 == 8, "test 4: solo prompt finished all 8 prefill chunks immediately");
    }

    // Test 5: a blocking request whose client hangs up is cancelled (submit's `alive`), not decoded to max_tokens.
    {
        MockConfig cfg;
        cfg.chunked_enabled = true;
        cfg.chunk_sz = 4;
        cfg.slots = 2;
        cfg.on_decode_step = [](int) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); };
        g_cfg = &cfg;

        tqllm::Model model("scheduler-chunked.fixture", "", 4096, 2);
        tqserve::Scheduler sched(tok, model, 4096);

        tqserve::ChatRequest req;
        req.chat = false;
        req.prompt_ids = make_prompt(8, 21);
        req.max_tokens = 3000;  // ~6 s of steps at 2 ms
        req.return_token_ids = true;

        const auto t0 = std::chrono::steady_clock::now();
        auto alive = [t0] { return std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(300); };
        const auto r = sched.submit(req, alive);
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        check(r.token_ids.size() < 3000, "test 5: a hung-up client's request stops before max_tokens");
        check(ms < 3000, "test 5: and returns within a check interval or two");
        const auto again = sched.submit([&] { auto q = req; q.max_tokens = 3; return q; }());
        check(again.error.empty() && again.token_ids.size() == 3, "test 5: the slot serves the next request");
    }

    // Test 5b: the engine throws while a hung-up client's answer is closed: that request fails, the server runs on (the
    // exception left the engine thread and ended the process).
    {
        MockConfig cfg;
        cfg.chunked_enabled = true;
        cfg.chunk_sz = 4;
        cfg.slots = 2;
        cfg.finish_fails = 1;
        cfg.on_decode_step = [](int) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); };
        g_cfg = &cfg;

        tqllm::Model model("scheduler-chunked.fixture", "", 4096, 2);
        tqserve::Scheduler sched(tok, model, 4096);

        tqserve::ChatRequest req;
        req.chat = false;
        req.prompt_ids = make_prompt(8, 21);
        req.max_tokens = 3000;
        req.return_token_ids = true;
        const auto t0 = std::chrono::steady_clock::now();
        const auto r = sched.submit(req, [t0] { return std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(100); });
        check(r.error.find("mock finish") != std::string::npos, "test 5b: the cancelled request reports the engine's error");
        const auto again = sched.submit([&] { auto q = req; q.max_tokens = 3; return q; }());
        check(again.error.empty() && again.token_ids.size() == 3, "test 5b: the server serves the next request");
    }

    // Test 6: Scheduler populates measured queue_ms and load_ms=0 (including positive queue_ms under slot contention).
    {
        MockConfig cfg;
        cfg.chunked_enabled = true;
        cfg.chunk_sz = 4;
        cfg.slots = 2;
        cfg.on_decode_step = [](int) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); };
        g_cfg = &cfg;

        tqllm::Model model("scheduler-chunked.fixture", "", 1024, 2);
        tqserve::Scheduler sched(tok, model, 1024);
        sched.set_limit(1);  // force second concurrent request to wait in queue

        tqserve::ChatRequest r_first, r_second;
        r_first.chat = false;
        r_first.prompt_ids = make_prompt(4, 1);
        r_first.max_tokens = 6;
        r_first.return_token_ids = true;

        r_second.chat = false;
        r_second.prompt_ids = make_prompt(4, 2);
        r_second.max_tokens = 3;
        r_second.return_token_ids = true;

        auto f_first = std::async(std::launch::async, [&] { return sched.submit(r_first); });
        while (sched.status_json().find("\"busy\":1") == std::string::npos) {
            std::this_thread::yield();
        }
        const auto res_second = sched.submit_stream(r_second, [](const std::vector<uint32_t> &) { return true; });
        const auto res_first = f_first.get();
        check(res_first.error.empty() && res_first.queue_ms >= 0.0 && res_first.load_ms == 0.0,
              "test 6: immediate request records queue_ms >= 0 and load_ms == 0");
        check(res_second.error.empty() && res_second.queue_ms >= 5.0 && res_second.load_ms == 0.0,
              "test 6: queued request behind busy 1-slot limit records positive queue_ms and load_ms == 0");

        // Verify SSE StreamWriter::close serializes queue_ms and load_ms in the final SSE chunk.
        const std::string saved_tc = tqserve::serve_options().think_close;
        tqserve::serve_options().think_close.clear();
        tqserve::ChatRequest sse_req;
        sse_req.chat = true;
        sse_req.stream = true;
        std::vector<std::string> frames;
        tqserve::StreamWriter sw(tok, sse_req, "tqllm", [&](const std::string & f) { frames.push_back(f); return true; });
        tqserve::serve_options().think_close = saved_tc;
        check(sw.close(res_second) && frames.size() >= 2 && frames.back() == "data: [DONE]\n\n",
              "test 6: StreamWriter::close ends with [DONE]");
        const std::string & final_sse = frames[frames.size() - 2];
        const auto jsse = tqllm::parse_json(final_sse.substr(6));
        const auto * tsse = jsse.get("timings");
        check(tsse && tsse->get("queue_ms") && tsse->get("queue_ms")->num >= 5.0 &&
              tsse->get("load_ms") && tsse->get("load_ms")->num == 0.0,
              "test 6: StreamWriter::close emits measured queue_ms and load_ms in final SSE chunk");
    }

    // Test 7 (#267): Scheduler releases held continuation state when the last in-flight thinking-budget request finishes.
    {
        MockConfig cfg;
        cfg.chunked_enabled = true;
        cfg.chunk_sz = 4;
        cfg.slots = 2;
        g_cfg = &cfg;

        tqllm::Model model("scheduler-chunked.fixture", "", 1024, 2);
        tqserve::Scheduler sched(tok, model, 1024);

        sched.begin_budget();
        sched.begin_budget();

        tqserve::ChatRequest p1, p2;
        p1.chat = false; p1.prompt_ids = make_prompt(4, 1); p1.max_tokens = 2; p1.continuation = 1;
        p2.chat = false; p2.prompt_ids = make_prompt(6, 1); p2.max_tokens = 2; p2.continuation = 2;
        check(sched.submit(p1).error.empty(), "test 7: phase 1 completes");
        check(sched.submit(p2).error.empty(), "test 7: phase 2 completes");

        sched.end_budget();  // one nested budget still active: must not clear continuation yet
        {
            std::lock_guard<std::mutex> lk(cfg.mu);
            check(cfg.continuations == std::vector<int>({1, 2}),
                  "test 7: nested end_budget keeps continuation active while another budget is running");
        }

        sched.end_budget();  // last budget finishes: must clear continuation(0) on engine thread
        {
            std::lock_guard<std::mutex> lk(cfg.mu);
            check(cfg.continuations == std::vector<int>({1, 2, 0}),
                  "test 7: final end_budget calls set_continuation(0) on engine thread");
        }
    }

    // Test 8 (PR #435): Bounded drain token budget while decoding + immediate 1-token / EOG finish inside drain.
    {
        // 8a: With a slot actively decoding, queued short prefills respect the 2048-token tick budget and yield for decode steps.
        MockConfig cfg;
        cfg.chunked_enabled = true;
        cfg.chunk_sz = 2048;
        cfg.slots = 6;
        g_cfg = &cfg;

        std::mutex step_mu;
        std::condition_variable step_cv;
        int d0_steps = 0;
        bool queued_ready = false;
        cfg.on_decode_step = [&](int slot) {
            if (slot != 0) return;
            std::unique_lock<std::mutex> lk(step_mu);
            ++d0_steps;
            step_cv.notify_all();
            if (d0_steps == 1) step_cv.wait(lk, [&] { return queued_ready; });
        };

        tqllm::Model model("scheduler-chunked.fixture", "", 4096, 6);
        tqserve::Scheduler sched(tok, model, 4096);
        sched.set_limit(6);

        tqserve::ChatRequest r0;
        r0.chat = false; r0.prompt_ids = make_prompt(64, 1); r0.max_tokens = 6; r0.return_token_ids = true;
        auto f0 = std::async(std::launch::async, [&] { return sched.submit(r0); });
        {
            std::unique_lock<std::mutex> lk(step_mu);
            step_cv.wait(lk, [&] { return d0_steps >= 1; });
        }
        std::vector<std::future<tqserve::DecodeResult>> f_pending;
        for (int i = 0; i < 4; ++i) {
            tqserve::ChatRequest rp;
            rp.chat = false; rp.prompt_ids = make_prompt(1024, uint32_t(2 + i)); rp.max_tokens = 2; rp.return_token_ids = true;
            f_pending.push_back(std::async(std::launch::async, [&, rp] { return sched.submit(rp); }));
        }
        // Wait until all 4 pending jobs enter active_/queue_ before unblocking slot 0's first decode step.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (std::chrono::steady_clock::now() < deadline &&
               sched.status_json().find("\"queued\":4") == std::string::npos &&
               sched.status_json().find("\"busy\":5") == std::string::npos) {
            std::this_thread::yield();
        }
        {
            std::lock_guard<std::mutex> lk(step_mu);
            queued_ready = true;
            step_cv.notify_all();
        }
        check(f0.get().error.empty(), "test 8a: decoding slot completes");
        for (auto & f : f_pending) check(f.get().error.empty(), "test 8a: pending slot completes");

        std::lock_guard<std::mutex> lk(cfg.mu);
        int prefills_since_d0 = 0;
        bool saw_d0_before_all_prefills = false;
        int prefills_seen = 0;
        for (const auto & ev : cfg.events) {
            if (ev.size() == 2 && ev[0] == 'P' && ev[1] != '0') {
                ++prefills_seen;
                ++prefills_since_d0;
            } else if (!ev.empty() && ev.find('0') != std::string::npos && (ev[0] == 'D' || ev[0] == 'B')) {
                if (prefills_seen > 0 && prefills_seen < 4) saw_d0_before_all_prefills = true;
                check(prefills_since_d0 <= 2, "test 8a: at most 2 x 1024-token prefills (<=2048 tokens) run between decode steps");
                prefills_since_d0 = 0;
            }
        }
        check(saw_d0_before_all_prefills, "test 8a: running decode steps before draining all 4 x 1024 pending prefills");
    }
    {
        // 8b: One-token (max_tokens=1) and immediate-EOG answers finish inside the drain instead of waiting for later prefills.
        for (int mode = 0; mode < 2; ++mode) {
            MockConfig cfg;
            cfg.chunked_enabled = true;
            cfg.chunk_sz = 2048;
            cfg.slots = 5;
            if (mode == 1) cfg.forced_first_tok = kMockEos;
            g_cfg = &cfg;

            std::mutex start_mu;
            std::condition_variable start_cv;
            bool prep_in_decode = false;
            bool release_prep = false;
            int batch_prefills = 0;
            bool first_finished_before_second_prefill = false;
            tqserve::Scheduler * sched_ptr = nullptr;
            cfg.on_decode_step = [&](int) {
                std::unique_lock<std::mutex> lk(start_mu);
                prep_in_decode = true;
                start_cv.notify_all();
                start_cv.wait(lk, [&] { return release_prep; });
            };
            cfg.on_prefill_chunk = [&](int, int) {
                std::unique_lock<std::mutex> lk(start_mu);
                if (!release_prep) return;  // ignore prep's prefill
                ++batch_prefills;
                if (batch_prefills == 2 && sched_ptr && sched_ptr->status_json().find("\"busy\":3") != std::string::npos) {
                    first_finished_before_second_prefill = true;
                }
            };

            tqllm::Model model("scheduler-chunked.fixture", "", 1024, 5);
            tqserve::Scheduler sched(tok, model, 1024);
            sched_ptr = &sched;
            sched.set_limit(5);

            // Hold the engine thread in prep's decode step while admitting all 4 target requests into the queue.
            tqserve::ChatRequest prep;
            prep.chat = false; prep.prompt_ids = make_prompt(16, 1); prep.max_tokens = 2; prep.ignore_eos = true;
            auto f_prep = std::async(std::launch::async, [&] { return sched.submit(prep); });
            {
                std::unique_lock<std::mutex> lk(start_mu);
                start_cv.wait(lk, [&] { return prep_in_decode; });
            }
            // Clear forced_first_tok only after prep finishes if needed; prep sets ignore_eos=true so it always decodes step 1.
            std::vector<std::future<tqserve::DecodeResult>> batch;
            for (int i = 0; i < 4; ++i) {
                tqserve::ChatRequest ri;
                ri.chat = false; ri.prompt_ids = make_prompt(64, uint32_t(2 + i)); ri.max_tokens = (mode == 0 ? 1u : 8u); ri.return_token_ids = true;
                batch.push_back(std::async(std::launch::async, [&, ri] { return sched.submit(ri); }));
            }
            const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (std::chrono::steady_clock::now() < dl && sched.status_json().find("\"queued\":4") == std::string::npos) {
                std::this_thread::yield();
            }
            {
                std::lock_guard<std::mutex> lk(start_mu);
                release_prep = true;
                start_cv.notify_all();
            }
            check(f_prep.get().error.empty(), "test 8b: prep request completes");
            for (auto & f : batch) {
                const auto res = f.get();
                check(res.error.empty() && res.completion_tokens == 1, "test 8b: 1-token/EOG answer produces exactly 1 token");
            }
            check(first_finished_before_second_prefill,
                  mode == 0 ? "test 8b: max_tokens=1 finishes first slot inside drain before second slot prefills"
                            : "test 8b: immediate EOG finishes first slot inside drain before second slot prefills");
        }
    }

    // Test 9: shutdown() releases a caller that waits for the engine thread (an image being prepared, a conversation being
    // fetched). tqserve waits for its connection threads before it destroys the scheduler.
    {
        MockConfig cfg;
        cfg.slots = 2;
        g_cfg = &cfg;
        std::promise<void> decoding, go;
        std::shared_future<void> release = go.get_future();
        std::atomic<bool> held{false}, asked{false};
        cfg.on_decode_step = [&](int) {
            if (!held.exchange(true)) decoding.set_value();
            release.wait();
        };
        tqllm::Model model("scheduler-chunked.fixture", "", 1024, 2);
        tqserve::Scheduler sched(tok, model, 1024);
        tqserve::ChatRequest r;
        r.chat = false; r.prompt_ids = make_prompt(4, 1); r.max_tokens = 40;
        auto running = std::async(std::launch::async, [&] { return sched.submit(r); });
        decoding.get_future().wait();
        auto waiting = std::async(std::launch::async, [&] {
            try { asked = true; sched.on_engine([](tqllm::Model &) { return 0; }); return std::string(); }
            catch (const std::exception & e) { return std::string(e.what()); }
        });
        while (!asked) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        auto stop = std::async(std::launch::async, [&] { sched.shutdown(); });
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        go.set_value();
        stop.get();
        check(running.get().error.find("shutting down") != std::string::npos, "test 9: the running request ends with the shutdown");
        if (waiting.wait_for(std::chrono::seconds(2)) != std::future_status::ready) {
            std::fprintf(stderr, "FAIL: test 9: a caller waiting for the engine thread is not released by the shutdown\n");
            std::_Exit(1);  // it would wait for ever
        }
        check(waiting.get().find("shutting down") != std::string::npos, "test 9: and it is told why");
    }

    // Test 10: cached_tokens is what the engine really reused, not the forecast: an engine may announce a kept prefix and
    // then read the whole prompt again. Every request path; an engine that does not report keeps its forecast.
    {
        struct Case { uint32_t forecast; int64_t really; uint32_t want; };
        for (const Case c : {Case{12, 0, 0}, Case{12, 8, 8}, Case{12, 12, 12}, Case{12, 99, 16}, Case{12, -1, 12}, Case{0, -1, 0}}) {
            tqserve::ChatRequest r;
            r.chat = false; r.prompt_ids = make_prompt(16, 3); r.max_tokens = 4;
            auto expect = [&](const char * path, const tqserve::DecodeResult & got) {
                const std::string json = tqserve::completion_json("m", got, false);
                const std::string want = "\"cached_tokens\":" + std::to_string(c.want) + "}";
                if (got.error.empty() && got.cached_tokens == c.want && json.find(want) != std::string::npos) return;
                std::fprintf(stderr, "FAIL: test 10: %s: forecast %u, really %lld: cached_tokens %u, not %u\n", path, c.forecast,
                             (long long) c.really, got.cached_tokens, c.want);
                ++fail;
            };
            for (const bool chunked : {false, true}) {
                MockConfig cfg;
                cfg.chunked_enabled = chunked; cfg.forecast = c.forecast; cfg.really_reused = c.really;
                g_cfg = &cfg;
                tqllm::Model model("scheduler-chunked.fixture", "", 1024, 2);
                tqserve::Scheduler sched(tok, model, 1024);
                expect(chunked ? "several slots, chunked" : "several slots", sched.submit(r));
            }
            MockConfig cfg;
            cfg.slots = 1; cfg.forecast = c.forecast; cfg.really_reused = c.really;
            g_cfg = &cfg;
            bool started = false;
            {
                tqllm::Model model("scheduler-chunked.fixture", "", 1024, 1);
                expect("one slot", tqserve::decode(tok, model, r, 1024, started));
            }
            tqllm::Model model("scheduler-chunked.fixture", "", 1024, 1);
            expect("one slot, streaming", tqserve::decode_stream(tok, model, r, 1024, [](const auto &) { return true; }, started));
        }
    }

    // Test 11: the kept state can go (a request started first took its memory) or come between the admission and the start:
    // an engine that only forecasts is asked again at the start, and that answer counts.
    for (const bool chunked : {false, true}) {
        for (const auto & [admitted, started] : {std::pair<uint32_t, uint32_t>{12, 0}, {12, 4}, {0, 12}}) {
            MockConfig cfg;
            cfg.chunked_enabled = chunked;
            cfg.forecast = admitted; cfg.forecast_calls = cfg.slots; cfg.forecast_later = started;  // the admission asks each slot once
            g_cfg = &cfg;
            tqllm::Model model("scheduler-chunked.fixture", "", 1024, 2);
            tqserve::Scheduler sched(tok, model, 1024);
            tqserve::ChatRequest r;
            r.chat = false; r.prompt_ids = make_prompt(16, 3); r.max_tokens = 4;
            const auto got = sched.submit(r);
            if (got.error.empty() && got.cached_tokens == started && cfg.forecast_calls < 0) continue;
            std::fprintf(stderr, "FAIL: test 11: %s: %u kept at the admission, %u at the start: cached_tokens %u\n",
                         chunked ? "chunked" : "whole", admitted, started, got.cached_tokens);
            ++fail;
        }
    }

    // Test 12: a chat with a thinking budget is two requests to the engine (thinking, answer). A prompt that waits for memory
    // or arrives between the two is not let in there: its start dropped the state the answer continues from, and the
    // answer waited for the whole prompt and then read its own again (RTX 5060 Ti, --np 2, a 91K prompt: 69 s).
    for (const bool refused_first : {true, false}) {
        MockConfig cfg;
        cfg.slots = 2;
        if (refused_first) { cfg.oom_slot = 1; cfg.oom_chunk = 1; }
        g_cfg = &cfg;
        std::promise<void> decoding, go;
        std::shared_future<void> release = go.get_future();
        std::atomic<bool> first{true};
        cfg.on_decode_step = [&](int s) { if (s == 0 && first.exchange(false)) { decoding.set_value(); release.wait(); } };
        tqllm::Model model("scheduler-chunked.fixture", "", 1024, 2);
        tqserve::Scheduler sched(tok, model, 1024);
        tqserve::ChatRequest chat, other;
        chat.chat = other.chat = false;
        chat.prompt_ids = make_prompt(4, 1); chat.max_tokens = 6; chat.return_token_ids = true;
        other.prompt_ids = make_prompt(8, 5); other.max_tokens = 3; other.return_token_ids = true;
        const auto queued = [&](const char * n) {
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (sched.status_json().find(std::string("\"queued\":") + n) == std::string::npos && std::chrono::steady_clock::now() < until) std::this_thread::yield();
        };
        std::future<tqserve::DecodeResult> late;
        {
            tqserve::Scheduler::BudgetScope scope(&sched, chat);
            auto thinking = chat; thinking.continuation = 1;
            auto one = std::async(std::launch::async, [&] { return sched.submit(thinking); });
            decoding.get_future().wait();
            if (refused_first) {
                late = std::async(std::launch::async, [&] { return sched.submit(other); });
                queued("1");
            }
            go.set_value();
            const auto a = one.get();
            check(a.error.empty() && a.finish_reason == "length", "test 12: the thinking ends at its budget");
            check(sched.status_json().find("\"busy\":1") != std::string::npos, "test 12: its slot stays the chat's");
            if (!refused_first) { late = std::async(std::launch::async, [&] { return sched.submit(other); }); queued("1"); }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));  // the server puts the answer's prompt together
            auto answer = chat; answer.continuation = 2;
            const auto b = sched.submit(answer);
            check(b.error.empty() && b.token_ids.size() == 6, "test 12: the answer is complete");
        }
        check(late.get().error.empty(), "test 12: the waiting prompt runs after it");
        std::lock_guard<std::mutex> lk(cfg.mu);
        // the phases the engine saw: nothing starts between the thinking (1) and the answer (2)
        size_t one = 0; while (one < cfg.continuations.size() && cfg.continuations[one] != 1) ++one;
        std::vector<int> after(cfg.continuations.begin() + std::ptrdiff_t(std::min(one, cfg.continuations.size())), cfg.continuations.end());
        while (!after.empty() && after.back() == 0) after.pop_back();
        check(after == (refused_first ? std::vector<int>({1, 0, 2}) : std::vector<int>({1, 2})),
              refused_first ? "test 12: a refused prompt waits for the answer" : "test 12: a prompt that arrives between the two waits for the answer");
        if (refused_first) check(cfg.oom_fired == 1, "test 12: the prompt was refused once");
        int own = 0;
        for (const auto & e : cfg.events) own += e == "P0";
        check(own >= 2, "test 12: the answer runs in the slot of its thinking");
    }
    // Test 13: a slot held for an answer that never comes is free again: at the end of the chat, or after a short wait when
    // the chat's connection hangs.
    for (const bool hangs : {false, true}) {
        MockConfig cfg;
        cfg.slots = 1;
        g_cfg = &cfg;
        tqllm::Model model("scheduler-chunked.fixture", "", 1024, 1);
        tqserve::Scheduler sched(tok, model, 1024);
        tqserve::ChatRequest chat, other;
        chat.chat = other.chat = false;
        chat.prompt_ids = make_prompt(4, 1); chat.max_tokens = 3;
        other.prompt_ids = make_prompt(8, 5); other.max_tokens = 3;
        auto scope = std::make_unique<tqserve::Scheduler::BudgetScope>(&sched, chat);
        auto thinking = chat; thinking.continuation = 1;
        check(sched.submit(thinking).error.empty(), "test 13: the thinking ends");
        auto late = std::async(std::launch::async, [&] { return sched.submit(other); });
        if (!hangs) scope.reset();
        const bool in_time = late.wait_for(std::chrono::seconds(hangs ? 10 : 1)) == std::future_status::ready;
        check(in_time, hangs ? "test 13: a hanging chat loses its slot" : "test 13: the end of the chat frees its slot");
        scope.reset();
        check(late.get().error.empty(), "test 13: the next prompt runs");
    }

    // Test 14: the client hangs up between the thinking and the answer. The answer's request is cancelled, and the slot is
    // free at once, though the chat's own scope is still open.
    {
        MockConfig cfg;
        cfg.slots = 1;
        g_cfg = &cfg;
        tqllm::Model model("scheduler-chunked.fixture", "", 1024, 1);
        tqserve::Scheduler sched(tok, model, 1024);
        tqserve::ChatRequest chat, other;
        chat.chat = other.chat = false;
        chat.prompt_ids = make_prompt(4, 1); chat.max_tokens = 3;
        other.prompt_ids = make_prompt(8, 5); other.max_tokens = 3;
        tqserve::Scheduler::BudgetScope scope(&sched, chat);
        auto thinking = chat; thinking.continuation = 1;
        check(sched.submit(thinking).error.empty(), "test 14: the thinking ends");
        const auto t0 = std::chrono::steady_clock::now();
        auto late = std::async(std::launch::async, [&] { return sched.submit(other); });
        auto answer = chat; answer.continuation = 2; answer.is_cancelled = [] { return true; };
        check(sched.submit(answer).finish_reason == "cancelled", "test 14: the answer of a client that is gone is cancelled");
        check(late.get().error.empty(), "test 14: the next prompt runs");
        check(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1), "test 14: and does not wait for the held slot to expire");
    }
    // Test 15: a prompt refused beside two running requests is tried again when one ends, at most once per running request,
    // and before every prompt that came later. With nothing else running it runs, or its client gets the error.
    for (const bool fits_alone : {true, false}) {
        MockConfig cfg;
        cfg.slots = 3;
        g_cfg = &cfg;
        const auto big = make_prompt(8, 5), later = make_prompt(8, 9);
        std::mutex mu;
        std::vector<char> order;  // starts: R(unning), B(ig), L(ater)
        std::promise<void> writing, go;
        std::shared_future<void> release = go.get_future();
        cfg.on_prefill_begin = [&](const std::vector<uint32_t> & p, int others) {
            std::lock_guard<std::mutex> lk(mu);
            order.push_back(p == big ? 'B' : p == later ? 'L' : 'R');
            if (p == big && (others > 0 || !fits_alone)) throw std::runtime_error("out of memory: mock, not enough host RAM");
        };
        std::atomic<bool> first{true};
        cfg.on_decode_step = [&](int) { if (first.exchange(false)) { writing.set_value(); release.wait(); } };
        tqllm::Model model("scheduler-chunked.fixture", "", 1024, 3);
        tqserve::Scheduler sched(tok, model, 1024);
        const auto send = [&](const std::vector<uint32_t> & ids, uint32_t n) {
            return std::async(std::launch::async, [&sched, ids, n] {
                tqserve::ChatRequest q;
                q.chat = false; q.prompt_ids = ids; q.max_tokens = n; q.return_token_ids = true;
                return sched.submit(q);
            });
        };
        const auto queued = [&](const char * n) {
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (sched.status_json().find(std::string("\"queued\":") + n) == std::string::npos && std::chrono::steady_clock::now() < until) std::this_thread::yield();
        };
        auto a = send(make_prompt(4, 1), 30);  // two replies of different length, then the big prompt and one more
        writing.get_future().wait();
        auto c = send(make_prompt(4, 2), 60);
        queued("1");
        auto b = send(big, 3);
        queued("2");
        auto l = send(later, 3);
        queued("3");
        go.set_value();
        const bool in_time = b.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
        check(in_time, "test 15: a refused prompt does not wait for ever");
        if (!in_time) std::_Exit(1);
        const auto rb = b.get();
        check(a.get().error.empty() && c.get().error.empty(), "test 15: the running replies are complete");
        if (fits_alone) check(rb.error.empty() && rb.token_ids.size() == 3, "test 15: alone it runs");
        else check(rb.error.find("out of memory") != std::string::npos, "test 15: alone and still too large: its client gets the error");
        check(l.get().error.empty(), "test 15: the later prompt runs");
        std::lock_guard<std::mutex> lk(mu);
        const auto tries = std::count(order.begin(), order.end(), 'B');
        check(tries == 3, "test 15: one try beside two, one beside one, one alone");
        check(!order.empty() && order.back() == 'L' && std::count(order.begin(), order.end(), 'L') == 1, "test 15: the later prompt never overtakes it");
    }

    // Tests 16 to 19: one chat (thinking, then answer) beside other prompts. No sleeps but in test 18, whose subject is time.
    const auto spin = [](const auto & ready) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!ready() && std::chrono::steady_clock::now() < until) std::this_thread::yield();
        return ready();
    };
    const auto status = [](tqserve::Scheduler & sched, const char * key, int n) {
        return sched.status_json().find("\"" + std::string(key) + "\":" + std::to_string(n)) != std::string::npos;
    };
    const auto request = [&](size_t tokens, uint32_t seed, uint32_t max_tokens, int phase = 0) {
        tqserve::ChatRequest q;
        q.chat = false; q.prompt_ids = make_prompt(tokens, seed); q.max_tokens = max_tokens; q.return_token_ids = true; q.continuation = phase;
        return q;
    };
    const auto start = [](tqserve::Scheduler & sched, const tqserve::ChatRequest & q) {
        return std::async(std::launch::async, [&sched, q] { return sched.submit(q); });
    };
    // the phases the engine saw from the thinking (1) on, up to the answer (2)
    const auto until_answer = [](MockConfig & cfg) {
        std::lock_guard<std::mutex> lk(cfg.mu);
        auto from = std::find(cfg.continuations.begin(), cfg.continuations.end(), 1);
        auto to = std::find(from, cfg.continuations.end(), 2);
        return std::vector<int>(from, to == cfg.continuations.end() ? to : to + 1);
    };

    // Test 16: a prompt is refused beside a held slot, and the chat gives the slot up before the prompt is back in the queue
    // (in the engine's step, before its next chunk, or while the engine forgets the prompt). No request is left that could end: the prompt is
    // tried again at once.
    enum class Gone { Abort, Step, Select };
    for (const Gone when : {Gone::Abort, Gone::Step, Gone::Select}) {
        const std::string at = when == Gone::Abort ? " (abort)" : when == Gone::Step ? " (step)" : " (before a chunk)";
        MockConfig cfg;
        cfg.slots = 2;
        g_cfg = &cfg;
        std::promise<void> writing, go, refused;
        std::shared_future<void> release = go.get_future();
        std::atomic<bool> first{true}, once{true}, gone{false};
        std::atomic<int> chunks{0};
        tqserve::Scheduler * sp = nullptr;
        const auto hang_up = [&] { refused.set_value(); gone = spin([&] { return status(*sp, "busy", 1); }); };
        cfg.on_decode_step = [&](int) { if (first.exchange(false)) { writing.set_value(); release.wait(); } };
        cfg.on_prefill_chunk = [&](int s, int chunk) {
            chunks = s == 1 ? chunk : int(chunks);
            if (when == Gone::Select || s != 1 || chunk != 3 || !once.exchange(false)) return;
            if (when == Gone::Step) hang_up();
            throw std::runtime_error("out of memory: mock, beside a kept state");
        };
        if (when == Gone::Abort) cfg.on_abort = [&](int) { hang_up(); };
        if (when == Gone::Select) cfg.on_select = [&](int s) {
            if (s != 1 || chunks != 1 || !once.exchange(false)) return;  // the turn after its first chunk
            hang_up();
            throw std::runtime_error("out of memory: mock, no chunk was started");
        };
        tqllm::Model model("scheduler-chunked.fixture", "", 1024, 2);
        tqserve::Scheduler sched(tok, model, 1024);
        sp = &sched;
        auto chat = request(4, 1, 3);
        auto scope = std::make_unique<tqserve::Scheduler::BudgetScope>(&sched, chat);
        auto thinking = chat; thinking.continuation = 1;
        auto one = start(sched, thinking);
        writing.get_future().wait();
        auto big = start(sched, request(16, 5, 3));
        spin([&] { return status(sched, "queued", 1); });
        go.set_value();
        check(one.get().error.empty(), "test 16: the thinking ends");
        refused.get_future().wait();
        scope.reset();
        const bool in_time = big.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
        check(gone, ("test 16: the slot was given up before the prompt was queued again" + at).c_str());
        check(in_time, ("test 16: the queue goes on" + at).c_str());
        if (!in_time) sched.shutdown();
        const auto got = big.get();
        check(got.error.empty() && got.token_ids.size() == 3, ("test 16: the prompt runs, no error" + at).c_str());
    }

    // Test 17: the thinking ran in slot 1 and slot 0 is free. The answer starts before the prompt that waits, whose start
    // would drop the state the answer continues from.
    for (const bool chunked : {false, true}) {
        MockConfig cfg;
        cfg.slots = 2; cfg.chunked_enabled = chunked;
        g_cfg = &cfg;
        std::promise<void> writing, go;
        std::shared_future<void> release = go.get_future();
        std::atomic<bool> first{true};
        cfg.on_decode_step = [&](int) { if (first.exchange(false)) { writing.set_value(); release.wait(); } };
        tqllm::Model model("scheduler-chunked.fixture", "", 1024, 2);
        tqserve::Scheduler sched(tok, model, 1024);
        auto before = start(sched, request(4, 9, 3));  // in slot 0, ends first
        writing.get_future().wait();
        std::future<tqserve::DecodeResult> late;
        {
            auto chat = request(4, 1, 12);
            tqserve::Scheduler::BudgetScope scope(&sched, chat);
            auto thinking = chat; thinking.continuation = 1;
            auto one = start(sched, thinking);
            spin([&] { return status(sched, "queued", 1); });
            go.set_value();
            check(one.get().error.empty() && before.get().error.empty(), "test 17: the thinking ends");
            late = start(sched, request(8, 5, 3));
            spin([&] { return status(sched, "queued", 1); });
            auto answer = chat; answer.continuation = 2;
            check(sched.submit(answer).error.empty(), "test 17: the answer is complete");
        }
        check(late.get().error.empty(), "test 17: the waiting prompt runs");
        check(until_answer(cfg) == std::vector<int>({1, 2}), chunked ? "test 17: chunked: nothing starts between the thinking and the answer"
                                                                     : "test 17: nothing starts between the thinking and the answer");
    }

    // Test 18: the engine is busy with another reply for longer than a held slot waits for its answer. The answer came in
    // time, so it keeps the slot.
    {
        MockConfig cfg;
        cfg.slots = 2;
        g_cfg = &cfg;
        std::promise<void> writing, go, busy;
        std::shared_future<void> release = go.get_future();
        std::atomic<bool> first{true}, alone{true};
        tqserve::Scheduler * sp = nullptr;
        cfg.on_decode_step = [&](int s) {
            if (first.exchange(false)) { writing.set_value(); release.wait(); return; }
            bool own = false;
            { std::lock_guard<std::mutex> lk(cfg.mu); own = s == 1 && cfg.events.back() == "D1"; }
            if (!own || !alone.exchange(false)) return;  // slot 1 writes alone: the thinking in slot 0 has ended
            busy.set_value();
            const auto t0 = std::chrono::steady_clock::now();
            spin([&] { return status(*sp, "queued", 2); });
            std::this_thread::sleep_until(t0 + std::chrono::milliseconds(2100));  // longer than the wait for an answer
        };
        tqllm::Model model("scheduler-chunked.fixture", "", 1024, 2);
        tqserve::Scheduler sched(tok, model, 1024);
        sp = &sched;
        std::future<tqserve::DecodeResult> late, other;
        {
            auto chat = request(4, 1, 4);
            tqserve::Scheduler::BudgetScope scope(&sched, chat);
            auto thinking = chat; thinking.continuation = 1;
            auto one = start(sched, thinking);
            writing.get_future().wait();
            other = start(sched, request(4, 9, 40));
            spin([&] { return status(sched, "queued", 1); });
            late = start(sched, request(8, 5, 3));
            spin([&] { return status(sched, "queued", 2); });
            go.set_value();
            check(one.get().error.empty(), "test 18: the thinking ends");
            busy.get_future().wait();
            auto answer = chat; answer.continuation = 2;
            check(sched.submit(answer).error.empty(), "test 18: the answer is complete");
        }
        check(late.get().error.empty() && other.get().error.empty(), "test 18: the other requests run");
        const auto seen = until_answer(cfg);  // 1, the start of `other`, 2
        check(seen == std::vector<int>({1, 0, 2}), "test 18: an answer that waits in the queue keeps its slot");
    }

    // Test 19: a prompt that already has a slot, but has not started, starts after the answer too: the thinking can end while
    // it waits behind another prompt's chunks (first case), or in the same round (the others).
    for (const int mode : {0, 1, 2}) {
        MockConfig cfg;
        cfg.slots = 3; cfg.chunked_enabled = mode != 2;
        g_cfg = &cfg;
        std::promise<void> writing, go, reading;
        std::shared_future<void> release = go.get_future();
        std::atomic<bool> first{true}, once{true};
        tqserve::Scheduler * sp = nullptr;
        cfg.on_decode_step = [&](int) { if (first.exchange(false)) { writing.set_value(); release.wait(); } };
        if (mode == 0) cfg.on_prefill_chunk = [&](int s, int) {
            if (s == 2 && once.exchange(false)) { reading.set_value(); spin([&] { return status(*sp, "queued", 1); }); }
        };
        tqllm::Model model("scheduler-chunked.fixture", "", 1024, 3);
        tqserve::Scheduler sched(tok, model, 1024);
        sp = &sched;
        auto before = start(sched, request(4, 9, mode ? 30 : 3));  // in slot 0
        writing.get_future().wait();
        std::future<tqserve::DecodeResult> long_one, late;
        {
            auto chat = request(4, 1, mode ? 1 : 12);  // in slot 1; mode 1, 2: its thinking is one token
            tqserve::Scheduler::BudgetScope scope(&sched, chat);
            auto thinking = chat; thinking.continuation = 1;
            auto one = start(sched, thinking);
            spin([&] { return status(sched, "queued", 1); });
            if (mode) {
                late = start(sched, request(8, 5, 3));  // in slot 2, let in together with the chat
                spin([&] { return status(sched, "queued", 2); });
                go.set_value();
            } else {
                long_one = start(sched, request(160, 7, 3));  // 40 chunks in slot 2; the thinking ends meanwhile
                spin([&] { return status(sched, "queued", 2); });
                go.set_value();
                reading.get_future().wait();
                late = start(sched, request(8, 5, 3));  // gets slot 0
            }
            check(one.get().error.empty(), "test 19: the thinking ends");
            auto answer = chat; answer.continuation = 2;
            check(sched.submit(answer).error.empty(), "test 19: the answer is complete");
        }
        check(late.get().error.empty() && before.get().error.empty() && (mode || long_one.get().error.empty()), "test 19: the other prompts run");
        check(until_answer(cfg) == (mode ? std::vector<int>({1, 2}) : std::vector<int>({1, 0, 2})),
              mode == 0 ? "test 19: a prompt that waits behind another one's chunks starts after the answer"
              : mode == 1 ? "test 19: chunked: a prompt let in together with the thinking starts after the answer"
                          : "test 19: a prompt let in together with the thinking starts after the answer");
    }

    // Test 20: as test 15, but the prompt is read in chunks and refused in the second one, after a turn in which it only
    // read. No later prompt gets a slot meanwhile: it would start in the refused prompt's place and be its next neighbour.
    {
        MockConfig cfg;
        cfg.slots = 3;
        g_cfg = &cfg;
        const auto big = make_prompt(12, 5), later = make_prompt(8, 9);
        std::mutex mu;
        std::vector<char> order;
        std::promise<void> writing, go;
        std::shared_future<void> release = go.get_future();
        cfg.on_prefill_begin = [&](const std::vector<uint32_t> & p, int others) {
            std::lock_guard<std::mutex> lk(mu);
            order.push_back(p == big ? 'B' : p == later ? 'L' : 'R');
            if (p == big && others > 1) throw std::runtime_error("out of memory: mock, beside two");
        };
        cfg.on_prefill_chunk = [&](int, int chunk) {
            std::lock_guard<std::mutex> lk(mu);
            if (chunk == 2 && order.back() == 'B' && std::count(order.begin(), order.end(), 'B') == 2) throw std::runtime_error("out of memory: mock, second chunk");
        };
        std::atomic<bool> first{true};
        cfg.on_decode_step = [&](int) { if (first.exchange(false)) { writing.set_value(); release.wait(); } };
        tqllm::Model model("scheduler-chunked.fixture", "", 1024, 3);
        tqserve::Scheduler sched(tok, model, 1024);
        auto a = start(sched, request(4, 1, 30));
        writing.get_future().wait();
        auto c = start(sched, request(4, 2, 60));
        spin([&] { return status(sched, "queued", 1); });
        auto b = start(sched, request(12, 5, 3));
        spin([&] { return status(sched, "queued", 2); });
        auto l = start(sched, request(8, 9, 3));
        spin([&] { return status(sched, "queued", 3); });
        go.set_value();
        check(b.get().error.empty() && a.get().error.empty() && c.get().error.empty() && l.get().error.empty(), "test 20: every request is complete");
        std::lock_guard<std::mutex> lk(mu);
        check(std::count(order.begin(), order.end(), 'B') == 3, "test 20: one try beside two, one beside one, one alone");
        check(order.back() == 'L', "test 20: the later prompt does not overtake it between two chunks");
    }

    // Test 21: MongrelKV export via Scheduler::try_on_engine_idle must reject (busy/409) when slot 0 is
    // actively decoding or held for a thinking-budget continuation, leaving slot 0 intact, and succeed once idle.
    {
        MockConfig cfg;
        cfg.slots = 2;
        cfg.hold_decode.store(true, std::memory_order_release);
        g_cfg = &cfg;
        std::promise<void> in_decode;
        std::atomic<bool> signalled{false};
        cfg.on_decode_step = [&](int slot) {
            if (slot == 0 && !signalled.exchange(true, std::memory_order_acq_rel)) {
                in_decode.set_value();
            }
        };
        tqllm::Model model("scheduler-chunked.fixture", "", 1024, 2);
        tqserve::Scheduler sched(tok, model, 1024);

        auto req0 = start(sched, request(4, 1, 4));
        in_decode.get_future().wait();

        // While slot 0 is actively decoding, try_on_engine_idle must refuse without touching slot 0.
        bool cb_ran = false;
        std::vector<uint8_t> wire;
        std::string eerr;
        const bool busy_ran = sched.try_on_engine_idle([&](tqllm::Model & m) {
            cb_ran = true;
            eerr = m.export_mongrel_kv(0, {1, 2, 3}, tqllm::MongrelKvExportOptions{}, wire);
        });
        check(!busy_ran, "test 21: try_on_engine_idle must return false while slot 0 is busy");
        check(!cb_ran, "test 21: busy export callback must not run");
        check(cfg.export_calls.load() == 0, "test 21: export_mongrel_kv must not run while slot 0 is busy");
        check(!cfg.export_saw_busy_slot.load(), "test 21: export must never observe a live slot");

        // Release slot 0 and verify it completes cleanly without corruption.
        cfg.hold_decode.store(false, std::memory_order_release);
        const auto res0 = req0.get();
        check(res0.error.empty() && res0.completion_tokens == 4,
              "test 21: live slot 0 request must complete intact after rejected export");

        // While a slot is held for a thinking-budget continuation, export must also be rejected.
        {
            auto chat = request(4, 2, 2);
            tqserve::Scheduler::BudgetScope scope(&sched, chat);
            auto think = chat;
            think.continuation = 1;
            check(sched.submit(think).error.empty(), "test 21: thinking phase completes and holds slot");
            bool held_cb = false;
            const bool held_ran = sched.try_on_engine_idle([&](tqllm::Model &) { held_cb = true; });
            check(!held_ran && !held_cb, "test 21: try_on_engine_idle must return false while a slot is held");
        }

        // Once all slots are idle, try_on_engine_idle succeeds and runs export_mongrel_kv cleanly.
        bool idle_cb = false;
        const bool idle_ran = sched.try_on_engine_idle([&](tqllm::Model & m) {
            idle_cb = true;
            eerr = m.export_mongrel_kv(0, {1, 2, 3}, tqllm::MongrelKvExportOptions{}, wire);
        });
        check(idle_ran && idle_cb, "test 21: try_on_engine_idle must succeed once all slots are idle");
        check(!cfg.export_saw_busy_slot.load(), "test 21: idle export must never observe a busy slot");
#if TQLLM_ENABLE_MONGRELKV
        check(eerr.empty() && cfg.export_calls.load() == 1 && wire.size() == 3u,
              "test 21: idle export_mongrel_kv succeeded with expected payload");
#else
        check(eerr.find("mongrel_kv_disabled") != std::string::npos && cfg.export_calls.load() == 0,
              "test 21: TQLLM_MONGRELKV=OFF reports disabled cleanly");
#endif
    }

    // Test 22: a request whose grammar cannot go on fails alone; its neighbour in the same batched step finishes.
    {
        MockConfig cfg;
        cfg.chunked_enabled = true; cfg.chunk_sz = 4; cfg.slots = 2; cfg.constraint_slot = 1;
        g_cfg = &cfg;
        std::promise<void> decoding, queued;
        std::shared_future<void> go = queued.get_future();
        std::atomic<int> steps{0};
        cfg.on_decode_step = [&](int s) { if (s == 0 && steps.fetch_add(1) == 0) { decoding.set_value(); go.wait(); } };
        tqllm::Model model("scheduler-chunked.fixture", "", 1024, 2);
        tqserve::Scheduler sched(tok, model, 1024);
        tqserve::ChatRequest a, b;
        a.chat = b.chat = false; a.return_token_ids = b.return_token_ids = true;
        a.prompt_ids = make_prompt(4, 1); a.max_tokens = 40;
        b.prompt_ids = make_prompt(4, 9); b.max_tokens = 30;
        auto fa = std::async(std::launch::async, [&] { return sched.submit(a); });
        decoding.get_future().wait();
        auto fb = std::async(std::launch::async, [&] { return sched.submit(b); });
        while (sched.status_json().find("\"queued\":0") != std::string::npos && sched.status_json().find("\"busy\":2") == std::string::npos) std::this_thread::yield();
        queued.set_value();
        const auto ra = fa.get(), rb = fb.get();
        check(rb.error.find("allows no token") != std::string::npos, "test 22: the request with the dead grammar reports it");
        check(ra.error.empty() && ra.token_ids.size() == 40, "test 22: its neighbour finishes");
        const auto rc = sched.submit(b);  // the slot is free again
        check(rc.error.empty() && rc.token_ids.size() == 30, "test 22: the slot serves the next request");
    }

    std::filesystem::remove_all(dir);
    std::printf(fail ? "scheduler-chunked-prefill: FAIL (%d)\n" : "scheduler-chunked-prefill: PASS\n", fail);
    return fail ? 1 : 0;
}
