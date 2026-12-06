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
    void spec_begin(const std::vector<uint32_t> &, uint32_t, int) override { text_started.set_value(); }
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
    explicit FailingImage(bool during_encode) : during_encode(during_encode) {}
    int embd() const override { return 256; }
    int align() const override { return 1; }
    void set_token_limits(int, int) override {}
    tqllm::VisionImage preprocess(const uint8_t *, int, int) const override { return {}; }
    const float * encode(const tqllm::VisionImage &, int & nx, int & ny, const MakeRoom &) override {
        vision_entered = true;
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
    if (argc != 2) throw std::runtime_error("expected encode, embeddings, direct, or direct-stream");
    const std::string mode = argv[1];
    const bool direct = mode == "direct" || mode == "direct-stream";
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
    vision.enc = std::make_unique<FailingImage>(during_encode);
    vision.pad_id = 2;
    tqserve::vision() = &vision;

    tqserve::ChatRequest text, image;
    text.prompt_ids = {1};
    image.prompt_ids = {2};
    image.images = {"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"};
    if (direct) {
        bool slot_started = false;
        try {
            if (mode == "direct-stream") {
                tqserve::decode_stream(tokenizer, model, image, 1024, [](const auto &) { return true; }, slot_started);
            } else {
                tqserve::decode(tokenizer, model, image, 1024, slot_started);
            }
        } catch (const std::exception & e) {
            if (slot_started || std::string(e.what()) != "injected vision allocation failure") throw;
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
