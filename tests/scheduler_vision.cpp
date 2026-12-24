#include "engine/registry.hpp"
#include "tools/serve/scheduler.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <future>
#include <stdexcept>
#include <thread>

namespace {
std::promise<void> text_started;
std::atomic<bool> vision_entered{false};

struct LifecycleEngine final : tqllm::Engine, tqllm::MemoryLoans {
    int cur_slot = 0;
    int text_slot = -1;
    bool throw_on_attach = false;
    std::atomic<bool> oom_once_on_image{false};
    bool image_oom_triggered = false;
    std::atomic<bool> release_text{false};
    std::promise<void> text_decoding;
    bool text_signaled = false;
    std::promise<void> image_oomed;
    std::atomic<int> lend_calls{0};
    std::atomic<int> return_calls{0};
    std::atomic<int> attach_calls{0};
    std::atomic<int> spec_begin_calls{0};
    std::atomic<int> return_calls_at_spec_begin{-1};
    bool * expected_freed = nullptr;
    bool seen_alive_during_attach = false;
    bool seen_freed_during_return = false;
    std::vector<uint32_t> slot_tokens[2];
    std::vector<PromptImage> slot_imgs[2];

    void select_slot(int s) override { cur_slot = s; }
    tqllm::MemoryLoans * memory_loans() override { return this; }
    int lend_device_memory(size_t) override { ++lend_calls; return 1; }
    void return_device_memory() noexcept override {
        ++return_calls;
        if (expected_freed && *expected_freed) seen_freed_during_return = true;
    }
    void set_prompt_images(const std::vector<PromptImage> & images) override {
        ++attach_calls;
        if (expected_freed && !*expected_freed) seen_alive_during_attach = true;
        if (throw_on_attach && !images.empty()) throw std::runtime_error("injected attach failure");
        for (const auto & im : images) {
            if (!im.emb) throw std::runtime_error("null image embedding");
            float v = 0.f;
            if (cudaMemcpy(&v, im.emb, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess || v != 1.25f)
                throw std::runtime_error("image embedding was freed or corrupted before set_prompt_images");
        }
        slot_imgs[cur_slot] = images;
    }
    void spec_begin(const std::vector<uint32_t> & prompt, uint32_t, int) override {
        ++spec_begin_calls;
        return_calls_at_spec_begin.store(return_calls.load(std::memory_order_acquire), std::memory_order_release);
        slot_tokens[cur_slot] = {1u};
        if (oom_once_on_image.load(std::memory_order_acquire) && slot_imgs[cur_slot].empty() && !text_signaled) {
            text_slot = cur_slot;
            text_signaled = true;
            text_decoding.set_value();
        }
        if (oom_once_on_image.load(std::memory_order_acquire) && !slot_imgs[cur_slot].empty() && !image_oom_triggered) {
            image_oom_triggered = true;
            image_oomed.set_value();
            throw std::runtime_error("out of memory");
        }
        (void)prompt;
    }
    bool spec_advance() override {
        if (cur_slot == text_slot && oom_once_on_image.load(std::memory_order_acquire) &&
            !release_text.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return true;
        }
        return false;
    }
    void spec_abort(int s) override { slot_imgs[s].clear(); slot_tokens[s].clear(); }
    std::vector<uint32_t> spec_finish(uint64_t *) override {
        if (cur_slot == text_slot) text_slot = -1;
        slot_imgs[cur_slot].clear();
        return slot_tokens[cur_slot];
    }
    const std::vector<uint32_t> & spec_tokens(int s) const override { return slot_tokens[s]; }
    void synchronize() override {}
    bool incremental() const override { return true; }
    int slots() const override { return 2; }
    uint32_t layers() const override { return 1; }
    uint32_t hidden() const override { return 256; }
    uint32_t vocab() const override { return 16; }
    uint32_t eos() const override { return 0; }
    uint32_t context() const override { return 1024; }
};

LifecycleEngine * g_lifecycle_eng = nullptr;

struct TextEngine final : tqllm::Engine {
    std::vector<uint32_t> cached;
    void spec_begin(const std::vector<uint32_t> & prompt, uint32_t, int) override {
        cached = prompt;
        text_started.set_value();
    }
    void spec_abort(int) override { cached.clear(); }
    uint32_t prefix_reuse(int, const std::vector<uint32_t> & prompt) const override {
        return prompt == cached ? uint32_t(cached.size()) : 0;
    }
    void set_prompt_images(const std::vector<PromptImage> & images) override {
        if (!images.empty()) throw std::runtime_error("injected image attachment failure");
    }
    bool spec_advance() override {
        if (!vision_entered) return true;
        if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("text saw a stale CUDA error");
        return false;
    }
    void synchronize() override {}
    bool incremental() const override { return true; }
    int slots() const override { return 2; }
    uint32_t layers() const override { return 1; }
    uint32_t hidden() const override { return 256; }
    uint32_t vocab() const override { return 16; }
    uint32_t eos() const override { return 0; }
    uint32_t context() const override { return 1024; }
};

struct FailingImage final : tqllm::VisionEncoder {
    bool during_encode;
    bool attach;
    int encode_calls = 0;
    float * embedding = nullptr;
    FailingImage(bool during_encode, bool attach) : during_encode(during_encode), attach(attach) {}
    ~FailingImage() override { if (embedding) cudaFree(embedding); }
    int embd() const override { return 256; }
    int align() const override { return 1; }
    void set_token_limits(int, int) override {}
    tqllm::VisionImage preprocess(const uint8_t *, int, int) const override { return {}; }
    size_t encode_bytes(const tqllm::VisionImage &) const override { return 0; }
    const float * encode(const tqllm::VisionImage &, int & nx, int & ny, const MakeRoom &) override {
        vision_entered = true;
        ++encode_calls;
        if (attach) {
            if (!embedding) {
                if (cudaMalloc(&embedding, size_t(embd()) * sizeof(float)) != cudaSuccess)
                    throw std::runtime_error("fixture could not allocate an embedding");
                std::vector<float> vals(size_t(embd()), 1.25f);
                if (cudaMemcpy(embedding, vals.data(), vals.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
                    throw std::runtime_error("fixture could not initialize embedding");
            }
            nx = ny = 1;
            return embedding;
        }
        if (during_encode) {
            void * p = nullptr;
            if (cudaMalloc(&p, size_t(1) << 50) == cudaSuccess) {
                cudaFree(p);
                throw std::runtime_error("test allocation unexpectedly succeeded");
            }
            throw std::runtime_error("injected vision allocation failure");
        }
        nx = ny = 1 << 20;  // The embedding allocation fails before it can read the returned pointer.
        return nullptr;
    }
};
}

int main(int argc, char ** argv) try {
    if (argc != 2) throw std::runtime_error("expected a vision failure mode");
    const std::string mode = argv[1];
    if (mode == "cache") {
        tqserve::Vision vision;
        auto * enc_raw = new FailingImage(false, true);
        vision.enc.reset(enc_raw);
        vision.pad_id = 2;
        vision.max_cache_bytes = 2u * 256u * sizeof(float);  // room for 2 cached images -> exercises LRU eviction
        tqserve::vision() = &vision;
        struct ResetVision { ~ResetVision() { tqserve::vision() = nullptr; } } reset_v;

        // Three distinct 1x1 PNGs (red, green, blue)
        const std::string png_a = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        const std::string png_a_ws = "data:image/png;base64, iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1Pe\nAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC ";
        const std::string png_b = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNg+M8AAAICAQB7CYF4AAAAAElFTkSuQmCC";
        const std::string png_c = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYPgPAAEDAQAIicLsAAAAAElFTkSuQmCC";

        // 1) Cold insert A + whitespace-normalized hit A + duplicate A in one prompt -> still 1 encode call
        tqserve::ChatRequest req1, req2, req_dup;
        req1.images = {png_a};
        req2.images = {png_a_ws};
        req_dup.images = {png_a, png_a};
        std::vector<uint32_t> p1 = {1, 2, 3}, p2 = {1, 2, 3}, pd = {1, 2, 3, 2, 4};
        tqserve::PreparedImages im1, im2, imd;
        const std::string e1 = tqserve::expand_images(req1, p1, im1, nullptr);
        const std::string e2 = tqserve::expand_images(req2, p2, im2, nullptr);
        const std::string ed = tqserve::expand_images(req_dup, pd, imd, nullptr);
        if (!e1.empty() || !e2.empty() || !ed.empty())
            throw std::runtime_error("expand_images failed: " + e1 + " / " + e2 + " / " + ed);
        if (enc_raw->encode_calls != 1)
            throw std::runtime_error("expected 1 encode call on repeated/whitespace/dup image, got " + std::to_string(enc_raw->encode_calls));
        if (im1.spans.size() != 1 || im2.spans.size() != 1 || imd.spans.size() != 2 ||
            im1.spans[0].key != im2.spans[0].key || im1.spans[0].emb == im2.spans[0].emb)
            throw std::runtime_error("cached image span/key/buffer mismatch");
        std::vector<float> h1(256), h2(256);
        if (cudaMemcpy(h1.data(), im1.spans[0].emb, 256 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h2.data(), im2.spans[0].emb, 256 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            throw std::runtime_error("failed reading cached embeddings");
        if (h1 != h2 || h1[0] != 1.25f) throw std::runtime_error("cached image embeddings differ");

        // 2) Insert B (cache=[A,B]), touch A (LRU order: B oldest, A newest), insert C -> evicts B, keeps A!
        tqserve::ChatRequest req_b, req_c;
        req_b.images = {png_b};
        req_c.images = {png_c};
        std::vector<uint32_t> pb = {1, 2, 3}, pa2 = {1, 2, 3}, pc = {1, 2, 3}, pa3 = {1, 2, 3}, pb2 = {1, 2, 3};
        tqserve::PreparedImages imb, ima2, imc, ima3, imb2;
        if (!tqserve::expand_images(req_b, pb, imb, nullptr).empty()) throw std::runtime_error("B encode failed");
        if (enc_raw->encode_calls != 2) throw std::runtime_error("expected encode_calls=2 after B");
        if (!tqserve::expand_images(req1, pa2, ima2, nullptr).empty()) throw std::runtime_error("A touch failed");
        if (enc_raw->encode_calls != 2) throw std::runtime_error("expected A cache hit before C");
        if (!tqserve::expand_images(req_c, pc, imc, nullptr).empty()) throw std::runtime_error("C encode failed");
        if (enc_raw->encode_calls != 3 || vision.cache.size() != 2 || vision.cache_bytes != vision.max_cache_bytes)
            throw std::runtime_error("expected LRU cap of 2 images after C");
        if (!tqserve::expand_images(req1, pa3, ima3, nullptr).empty()) throw std::runtime_error("A post-evict failed");
        if (enc_raw->encode_calls != 3) throw std::runtime_error("expected A to remain cached after B eviction");
        if (!tqserve::expand_images(req_b, pb2, imb2, nullptr).empty()) throw std::runtime_error("B re-encode failed");
        if (enc_raw->encode_calls != 4) throw std::runtime_error("expected B to be evicted and re-encoded");

        // 3) Multi-image partial failure must not leave partial GPU allocations in images.mem
        tqserve::ChatRequest req_fail;
        req_fail.images = {png_a, "data:image/png;base64,!!!invalid!!!"};
        std::vector<uint32_t> pf = {1, 2, 3, 2, 4};
        tqserve::PreparedImages imf;
        if (tqserve::expand_images(req_fail, pf, imf, nullptr).empty())
            throw std::runtime_error("expected partial-failure image request to return error");
        if (imf.mem != nullptr || !imf.spans.empty())
            throw std::runtime_error("partial-failure expand_images leaked images.mem");

        // 4) Optional end_id (e.g. llama.cpp pixtral mmproj [IMG_END]) is appended right after each image span
        vision.end_id = 13;
        tqserve::ChatRequest req_end;
        req_end.images = {png_a, png_c};
        std::vector<uint32_t> pe = {1, 2, 3, 2, 4};
        tqserve::PreparedImages ime;
        const std::string ee = tqserve::expand_images(req_end, pe, ime, nullptr);
        if (!ee.empty()) throw std::runtime_error("expand_images with end_id failed: " + ee);
        const std::vector<uint32_t> want_pe = {1, 2, 13, 3, 2, 13, 4};
        if (pe != want_pe || ime.spans.size() != 2 || ime.spans[0].at != 1 || ime.spans[1].at != 4)
            throw std::runtime_error("expand_images with end_id produced wrong prompt or span positions");
        vision.end_id = ~0u;

        // 5) max_cache_bytes == 0 disables both lookups (even with existing entries) and insertions
        vision.max_cache_bytes = 0;
        const int calls_before_off = enc_raw->encode_calls;
        std::vector<uint32_t> po0 = {1, 2, 3}, po1 = {1, 2, 3}, po2 = {1, 2, 3};
        tqserve::PreparedImages imo0, imo1, imo2;
        if (!tqserve::expand_images(req1, po0, imo0, nullptr).empty())
            throw std::runtime_error("expand_images failed with cache disabled (pre-existing entry)");
        if (enc_raw->encode_calls != calls_before_off + 1)
            throw std::runtime_error("max_cache_bytes=0 must bypass pre-existing cache entries");
        vision.cache.clear();
        vision.cache_bytes = 0;
        if (!tqserve::expand_images(req1, po1, imo1, nullptr).empty() ||
            !tqserve::expand_images(req1, po2, imo2, nullptr).empty())
            throw std::runtime_error("expand_images failed with cache disabled");
        if (enc_raw->encode_calls != calls_before_off + 3 || !vision.cache.empty() || vision.cache_bytes != 0)
            throw std::runtime_error("max_cache_bytes=0 must disable caching");

        std::puts("PASS: vision host-RAM LRU cache + end_id (hit, whitespace, dup, LRU eviction, partial-fail cleanup, off)");
        return 0;
    }
    if (mode == "release") {
        struct LendingEncoder final : tqllm::VisionEncoder {
            float * embedding = nullptr;
            ~LendingEncoder() override { if (embedding) cudaFree(embedding); }
            int embd() const override { return 256; }
            int align() const override { return 1; }
            void set_token_limits(int, int) override {}
            tqllm::VisionImage preprocess(const uint8_t *, int, int) const override { return {}; }
            size_t encode_bytes(const tqllm::VisionImage &) const override { return 1024; }
            const float * encode(const tqllm::VisionImage &, int & nx, int & ny, const MakeRoom & make_room) override {
                if (make_room) make_room(1024, 0);
                if (!embedding) {
                    if (cudaMalloc(&embedding, size_t(embd()) * sizeof(float)) != cudaSuccess)
                        throw std::runtime_error("fixture could not allocate an embedding");
                    std::vector<float> vals(size_t(embd()), 1.25f);
                    if (cudaMemcpy(embedding, vals.data(), vals.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
                        throw std::runtime_error("fixture could not initialize embedding");
                }
                nx = ny = 1;
                return embedding;
            }
        };

        g_lifecycle_eng = nullptr;
        tqllm::register_engine({"test-scheduler-vision-release",
            [](const std::filesystem::path & p) { return p == "scheduler-vision-release.fixture"; },
            [](const std::string &, const std::string &, uint32_t, int, const tqllm::EngineOptions &) -> std::unique_ptr<tqllm::Engine> {
                auto e = std::make_unique<LifecycleEngine>();
                g_lifecycle_eng = e.get();
                return e;
            }});
        tqllm::Tokenizer tokenizer;
        tqserve::serve_options().think_open.clear();
        tqllm::Model model("scheduler-vision-release.fixture", "", 1024, 2);
        LifecycleEngine * eng_ptr = g_lifecycle_eng;
        tqserve::Vision vision;
        vision.enc = std::make_unique<LendingEncoder>();
        vision.pad_id = 2;
        tqserve::vision() = &vision;
        struct ResetVision { ~ResetVision() { tqserve::vision() = nullptr; } } reset_v;

        // 1) attach_and_release_prompt_images: frees PreparedImages::mem BEFORE return_device_memory(), on success and throw.
        {
            float * d_buf = nullptr;
            if (cudaMalloc(&d_buf, 256 * sizeof(float)) != cudaSuccess) throw std::runtime_error("cudaMalloc failed");
            std::vector<float> vals(256, 1.25f);
            if (cudaMemcpy(d_buf, vals.data(), vals.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
                throw std::runtime_error("cudaMemcpy failed");
            bool freed = false;
            eng_ptr->expected_freed = &freed;
            eng_ptr->seen_alive_during_attach = false;
            eng_ptr->seen_freed_during_return = false;
            eng_ptr->return_calls = 0;
            tqserve::PreparedImages pi;
            pi.spans.push_back({0u, 1, 1, d_buf, 42ull});
            pi.mem = std::shared_ptr<void>(d_buf, [&freed](void * p) { cudaFree(p); freed = true; });
            tqserve::attach_and_release_prompt_images(model, pi);
            if (!freed || !pi.spans.empty() || pi.mem != nullptr ||
                !eng_ptr->seen_alive_during_attach || !eng_ptr->seen_freed_during_return || eng_ptr->return_calls != 1)
                throw std::runtime_error("attach_and_release_prompt_images failed ordering contract");

            float * d_buf2 = nullptr;
            if (cudaMalloc(&d_buf2, 256 * sizeof(float)) != cudaSuccess) throw std::runtime_error("cudaMalloc failed");
            bool freed2 = false;
            eng_ptr->expected_freed = &freed2;
            eng_ptr->seen_freed_during_return = false;
            eng_ptr->return_calls = 0;
            eng_ptr->throw_on_attach = true;
            tqserve::PreparedImages pi2;
            pi2.spans.push_back({0u, 1, 1, d_buf2, 43ull});
            pi2.mem = std::shared_ptr<void>(d_buf2, [&freed2](void * p) { cudaFree(p); freed2 = true; });
            bool threw = false;
            try { tqserve::attach_and_release_prompt_images(model, pi2); }
            catch (const std::runtime_error &) { threw = true; }
            eng_ptr->throw_on_attach = false;
            eng_ptr->expected_freed = nullptr;
            if (!threw || !freed2 || !pi2.spans.empty() || pi2.mem != nullptr ||
                !eng_ptr->seen_freed_during_return || eng_ptr->return_calls != 1)
                throw std::runtime_error("attach_and_release_prompt_images must release and refill on throw");
        }

        const std::string png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        tqserve::ChatRequest img_req;
        img_req.prompt_ids = {1, 2, 3};
        img_req.images = {png};

        // 2) Direct decode() & decode_stream() release vision buffers and call return_device_memory() BEFORE spec_begin().
        for (bool streaming : {false, true}) {
            eng_ptr->lend_calls = eng_ptr->return_calls = 0;
            eng_ptr->return_calls_at_spec_begin = -1;
            bool slot_started = false;
            const auto res = streaming
                ? tqserve::decode_stream(tokenizer, model, img_req, 1024, [](const auto &) { return true; }, slot_started)
                : tqserve::decode(tokenizer, model, img_req, 1024, slot_started);
            if (!res.error.empty() || !slot_started || eng_ptr->lend_calls != 1 || eng_ptr->return_calls_at_spec_begin != 2)
                throw std::runtime_error("direct decode/decode_stream did not refill deferred vision loans before spec_begin");
        }

        // 3) Direct decode() early error (prompt > context - 64) and pre-start cancel still call return_device_memory().
        {
            eng_ptr->lend_calls = eng_ptr->return_calls = 0;
            bool slot_started = false;
            const auto res = tqserve::decode(tokenizer, model, img_req, 64, slot_started);
            if (res.error.empty() || eng_ptr->lend_calls != 1 || eng_ptr->return_calls != 2)
                throw std::runtime_error("direct decode context-overflow path missed return_device_memory after freeing images");
        }
        {
            tqserve::ChatRequest cancel_req = img_req;
            cancel_req.is_cancelled = [] { return true; };
            eng_ptr->lend_calls = eng_ptr->return_calls = 0;
            bool slot_started = false;
            const auto res = tqserve::decode(tokenizer, model, cancel_req, 1024, slot_started);
            if (res.finish_reason != "cancelled" || eng_ptr->lend_calls != 1 || eng_ptr->return_calls != 2)
                throw std::runtime_error("direct decode pre-start cancel missed return_device_memory after freeing images");
        }

        // 4) Scheduler: others == 0 releases before spec_begin; others > 0 retains images for OOM requeue then releases on retry;
        //    prepare_job context-overflow failure calls return_device_memory on the engine thread.
        {
            tqserve::Scheduler scheduler(tokenizer, model, 128);
            // 4a) Idle scheduler (others == 0): releases and refills before spec_begin.
            eng_ptr->lend_calls = eng_ptr->return_calls = 0;
            eng_ptr->return_calls_at_spec_begin = -1;
            const auto r_idle = scheduler.submit(img_req);
            if (!r_idle.error.empty() || eng_ptr->lend_calls != 1 || eng_ptr->return_calls_at_spec_begin != 2)
                throw std::runtime_error("Scheduler idle image submit did not release/refill before spec_begin");

            // 4b) prepare_job context-overflow after expand_images still calls return_device_memory.
            tqserve::ChatRequest big_req = img_req;
            big_req.prompt_ids.assign(65, 1u);
            big_req.prompt_ids[10] = 2u;
            eng_ptr->lend_calls = eng_ptr->return_calls = 0;
            const auto r_big = scheduler.submit(big_req);
            if (r_big.error.empty() || eng_ptr->lend_calls != 1 || eng_ptr->return_calls != 2)
                throw std::runtime_error("Scheduler prepare_job error missed return_device_memory");

            // 4c) Concurrent text slot (others == 1): OOM requeue keeps image buffers live until retry with others == 0.
            eng_ptr->oom_once_on_image.store(true, std::memory_order_release);
            eng_ptr->image_oom_triggered = false;
            eng_ptr->release_text.store(false, std::memory_order_release);
            tqserve::ChatRequest text_req;
            text_req.prompt_ids = {1};
            auto f_text = eng_ptr->text_decoding.get_future();
            auto f_oom = eng_ptr->image_oomed.get_future();
            auto text_fut = std::async(std::launch::async, [&] { return scheduler.submit(text_req); });
            if (f_text.wait_for(std::chrono::seconds(5)) != std::future_status::ready)
                throw std::runtime_error("concurrent text job did not start decoding");
            eng_ptr->lend_calls.store(0, std::memory_order_release);
            eng_ptr->return_calls.store(0, std::memory_order_release);
            eng_ptr->return_calls_at_spec_begin.store(-1, std::memory_order_release);
            auto img_fut = std::async(std::launch::async, [&] { return scheduler.submit(img_req); });
            if (f_oom.wait_for(std::chrono::seconds(5)) != std::future_status::ready)
                throw std::runtime_error("concurrent image job did not hit injected OOM beside active text slot");
            if (eng_ptr->return_calls_at_spec_begin.load(std::memory_order_acquire) != 1)
                throw std::runtime_error("Scheduler with others > 0 released images prematurely before OOM requeue");
            eng_ptr->release_text.store(true, std::memory_order_release);
            const auto r_text = text_fut.get();
            const auto r_img = img_fut.get();
            if (!r_text.error.empty() || !r_img.error.empty() ||
                eng_ptr->return_calls_at_spec_begin.load(std::memory_order_acquire) != 2)
                throw std::runtime_error("Scheduler OOM-requeued image job failed retry or missed pre-prefill release");
        }

        std::puts("PASS: vision prompt image release & deferred return_device_memory lifecycle");
        return 0;
    }
    const bool attach = mode == "attach" || mode == "attach-stream";
    const bool stream = mode == "direct-stream" || mode == "attach-stream";
    const bool direct = mode == "direct" || stream || attach;
    if (!direct && mode != "encode" && mode != "embeddings") throw std::runtime_error("unknown vision test mode");
    const bool during_encode = mode != "embeddings";
    tqllm::register_engine({"test-scheduler-vision",
        [](const std::filesystem::path & p) { return p == "scheduler-vision.fixture"; },
        [](const std::string &, const std::string &, uint32_t, int, const tqllm::EngineOptions &) -> std::unique_ptr<tqllm::Engine> {
            return std::make_unique<TextEngine>();
        }});
    tqllm::Tokenizer tokenizer;
    tqserve::serve_options().think_open.clear();  // This fixture supplies token IDs, not a loaded vocabulary.
    tqllm::Model model("scheduler-vision.fixture", "", 1024, 2);
    tqserve::Vision vision;
    vision.enc = std::make_unique<FailingImage>(during_encode, attach);
    vision.pad_id = 2;
    tqserve::vision() = &vision;

    tqserve::ChatRequest text, image;
    text.prompt_ids = {1};
    image.prompt_ids = {2};
    image.images = {"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"};
    if (direct) {
        model.spec_begin(text.prompt_ids, 1, 0);
        if (model.prefix_reuse(0, text.prompt_ids) == 0) throw std::runtime_error("fixture did not cache the prior prefix");
        bool slot_started = false;
        try {
            if (stream) {
                tqserve::decode_stream(tokenizer, model, image, 1024, [](const auto &) { return true; }, slot_started);
            } else {
                tqserve::decode(tokenizer, model, image, 1024, slot_started);
            }
        } catch (const std::exception & e) {
            if (slot_started) model.spec_abort(0);
            const char * expected = attach ? "injected image attachment failure" : "injected vision allocation failure";
            if (std::string(e.what()) != expected) throw;
            if (model.prefix_reuse(0, text.prompt_ids) == 0) throw std::runtime_error("image failure discarded a reusable prefix");
            std::puts("PASS: direct image failure leaves the existing slot untouched");
            return 0;
        }
        throw std::runtime_error("expected failed image preparation");
    }

    tqserve::Scheduler scheduler(tokenizer, model, 1024);
    auto active = text_started.get_future();
    auto text_reply = std::async(std::launch::async, [&] { return scheduler.submit(text); });
    const bool started = active.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    std::string image_error;
    bool threw = false;
    if (started) {
        try { image_error = scheduler.submit(image).error; }
        catch (const std::exception & e) { threw = true; image_error = e.what(); }
    }
    const bool encoded = vision_entered.exchange(true);
    const auto text_result = text_reply.get();
    if (!started || !encoded) throw std::runtime_error("image preparation did not run beside an active text slot");
    const char * expected = during_encode ? "injected vision allocation failure" : "out of device memory for image embeddings";
    if (threw != during_encode) throw std::runtime_error("image failure used the wrong error channel");
    if (image_error.find(expected) == std::string::npos) throw std::runtime_error("wrong image error: " + image_error);
    if (!text_result.error.empty()) throw std::runtime_error(text_result.error);
    std::puts("PASS: failed image preparation leaves the active text slot running");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
