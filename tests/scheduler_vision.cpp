#include "engine/registry.hpp"
#include "tools/serve/scheduler.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <future>
#include <stdexcept>

namespace {
std::promise<void> text_started;
std::atomic<bool> vision_entered{false};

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
