// Regression tests for CUDA fault teardown (#261 / #190):
// 1. Destroying a stream owner whose destructor calls MixedExpertCache::release_miss_stream() after a sticky
//    CUDA fault must not throw or call std::terminate(), and set_host_tier(nullptr) must clear host_tier().
// 2. Through tqserve::Scheduler, a sticky CUDA fault during a request returns a "generation failed: " error,
//    runs spec_abort() (destroying the bound stream owner without std::terminate()), sets context_lost(),
//    and exits cleanly with tqserve::kContextLostStatus (70).
// 3. Through tqserve::Scheduler, a non-sticky CUDA OOM during a request fails cleanly with "generation failed: ",
//    clears the stale CUDA error via check_cuda_context(), and lets the next request succeed.
// Each case runs in a forked child because a sticky CUDA fault poisons the CUDA context for the process;
// the parent process never initializes CUDA.
#include "engine/registry.hpp"
#include "experts/host_expert_tier.hpp"
#include "experts/packed_experts.hpp"
#include "experts/tq3_expert_cache.hpp"
#include "tools/serve/scheduler.hpp"

#include <cuda_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace tqllm;

constexpr uint32_t kMockVocab = 16;
constexpr uint32_t kMockEos = 15;
constexpr char kFixture[] = "cuda-teardown.fixture";

struct TinyExperts {
    static constexpr int kLayers = 1;
    static constexpr int kExperts = 4;
    static constexpr int kHidden = 256;
    static constexpr int kFf = 256;
    static constexpr int kSlots = 2;
    static constexpr uint32_t kType = 21;  // IQ3_S

    std::vector<std::array<std::vector<char>, 3>> raw;

    TinyExperts() : raw(size_t(kLayers) * kExperts) {
        uint64_t qk = 0, qb = 0;
        if (!gguf_block_layout(kType, qk, qb)) throw std::runtime_error("missing IQ3_S layout");
        const uint16_t fp16_small = 0x211e;  // ~0.01f
        for (size_t i = 0; i < raw.size(); ++i) {
            for (int p = 0; p < 3; ++p) {
                auto & buf = raw[i][size_t(p)];
                buf.assign(size_t(kHidden) * kFf / qk * qb, char((i * 17 + p * 31) & 0xff));
                for (size_t o = 0; o < buf.size(); o += qb) std::memcpy(buf.data() + o, &fp16_small, 2);
            }
        }
    }

    std::array<ExpertPayload, 3> payload(int l, int e) const {
        std::array<ExpertPayload, 3> out{};
        const auto & r = raw[size_t(l * kExperts + e)];
        for (int p = 0; p < 3; ++p) out[size_t(p)] = {kType, {r[size_t(p)].data(), r[size_t(p)].size()}};
        return out;
    }

    std::vector<std::vector<char>> repack_all() const {
        std::vector<std::vector<char>> packed(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            for (const auto & part : repack_expert(payload(0, int(i)), kHidden, kFf, false))
                packed[i].insert(packed[i].end(), part.begin(), part.end());
        }
        return packed;
    }
};

// Mirrors FlashNext DecodeModel's miss_stream lifecycle: binds in constructor, releases in destructor.
struct StreamOwner {
    MixedExpertCache & cache;
    cudaStream_t miss_stream = nullptr;
    explicit StreamOwner(MixedExpertCache & c) : cache(c) {
        const cudaError_t e = cudaStreamCreateWithFlags(&miss_stream, cudaStreamNonBlocking);
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        cache.set_miss_stream(miss_stream);
    }
    ~StreamOwner() {
        if (miss_stream) {
            cache.release_miss_stream(miss_stream);
            (void) cudaStreamSynchronize(miss_stream);
            (void) cudaStreamDestroy(miss_stream);
        }
    }
    StreamOwner(const StreamOwner &) = delete;
    StreamOwner & operator=(const StreamOwner &) = delete;
};

int device_present(int) {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0 ? 0 : 77;
}

// Case 1: Destructor calling release_miss_stream() and set_host_tier(nullptr) after a sticky CUDA fault.
int cache_teardown_after_sticky_fault(int) {
    TinyExperts data;
    const auto packed = data.repack_all();
    const size_t block = packed[0].size();
    char * tier_mem = nullptr;
    if (cudaMallocHost(reinterpret_cast<void **>(&tier_mem), size_t(TinyExperts::kExperts) * block) != cudaSuccess)
        return 10;
    {
        HostExpertTier tier(
            TinyExperts::kLayers, TinyExperts::kExperts, std::vector<size_t>{block},
            tier_mem, size_t(TinyExperts::kExperts) * block,
            [&](int l, int e, char * dst) {
                std::memcpy(dst, packed[size_t(l * TinyExperts::kExperts + e)].data(), block);
            }, 2);
        MixedExpertCache cache(TinyExperts::kLayers, TinyExperts::kExperts, TinyExperts::kHidden, TinyExperts::kFf,
                               TinyExperts::kSlots, size_t(16) << 20,
                               [&](int l, int e) { return data.payload(l, e); }, nullptr);
        cache.set_host_tier(&tier, /*prefetch=*/false);
        {
            StreamOwner owner(cache);
            if (!cache.split()) return 11;
            cache.prepare(0, {0, 1});
            cache.wait_misses();
            if (cudaDeviceSynchronize() != cudaSuccess) return 12;

            // Inject a real sticky illegal-memory-access kernel fault before ~StreamOwner() runs.
            tqllm_cuda::debug_device_fault();
            (void) cudaDeviceSynchronize();
        }
        if (cache.split()) return 13;

        // set_host_tier(nullptr) throws on the sticky CUDA error, but must still detach host_tier().
        try { cache.set_host_tier(nullptr); } catch (const std::exception &) {}
        if (cache.host_tier() != nullptr) return 14;
    }
    (void) cudaFreeHost(tier_mem);
    return 0;
}

enum class FaultMode { Sticky, NonStickyOom };

struct FaultTestState {
    FaultMode mode = FaultMode::Sticky;
    std::atomic<int> calls{0};
    std::atomic<int> aborts{0};
    std::atomic<bool> fault_injected{false};
    std::atomic<bool> split_after_abort{true};
};

FaultTestState * g_fault_state = nullptr;

class FaultTestEngine final : public Engine {
public:
    FaultTestEngine()
        : data_(),
          cache_(TinyExperts::kLayers, TinyExperts::kExperts, TinyExperts::kHidden, TinyExperts::kFf,
                 TinyExperts::kSlots, size_t(16) << 20,
                 [this](int l, int e) { return data_.payload(l, e); }, nullptr) {}

    uint32_t context() const override { return 1024; }
    uint32_t layers() const override { return TinyExperts::kLayers; }
    uint32_t hidden() const override { return TinyExperts::kHidden; }
    uint32_t vocab() const override { return kMockVocab; }
    uint32_t eos() const override { return kMockEos; }
    void synchronize() override {}
    bool incremental() const override { return true; }

    void spec_begin(const std::vector<uint32_t> &, uint32_t, int) override {
        const int call = ++g_fault_state->calls;
        tokens_.clear();
        owner_ = std::make_unique<StreamOwner>(cache_);
        cache_.prepare(0, {0, 1});
        cache_.wait_misses();
        if (cudaDeviceSynchronize() != cudaSuccess)
            throw std::runtime_error("unexpected sync error before fault injection");

        if (call == 1) {
            if (g_fault_state->mode == FaultMode::Sticky) {
                tqllm_cuda::debug_device_fault();
                const cudaError_t e = cudaDeviceSynchronize();
                if (e == cudaSuccess) throw std::runtime_error("debug_device_fault did not fail");
                g_fault_state->fault_injected.store(true);
                throw std::runtime_error(cudaGetErrorString(e));
            }
            void * p = nullptr;
            const cudaError_t e = cudaMalloc(&p, size_t(1) << 50);  // guaranteed non-sticky OOM
            if (e == cudaSuccess) {
                (void) cudaFree(p);
                throw std::runtime_error("1 PiB cudaMalloc unexpectedly succeeded");
            }
            if (e == cudaErrorMemoryAllocation) g_fault_state->fault_injected.store(true);
            throw std::runtime_error(cudaGetErrorString(e));
        }

        // Request 2 (non-sticky recovery): verify cache re-binding and miss path work cleanly.
        cache_.prepare(0, {2, 3});
        cache_.wait_misses();
        if (cudaDeviceSynchronize() != cudaSuccess)
            throw std::runtime_error("sync failed on recovery request");
        tokens_.push_back(1);
    }

    void spec_abort(int) override {
        (void) cudaDeviceSynchronize();
        // On sticky fault, mirror FlashNextEngine::spec_abort (cudaGetLastError cannot clear sticky errors).
        // On non-sticky OOM, leave the error pending so Scheduler's check_cuda_context() clears it too.
        if (g_fault_state->mode == FaultMode::Sticky) (void) cudaGetLastError();
        owner_.reset();
        g_fault_state->split_after_abort.store(cache_.split());
        ++g_fault_state->aborts;
    }

    const std::vector<uint32_t> & spec_tokens(int) const override { return tokens_; }
    std::vector<uint32_t> spec_finish(uint64_t * stats) override {
        if (stats) std::memset(stats, 0, 5 * sizeof(uint64_t));
        owner_.reset();
        return tokens_;
    }

private:
    TinyExperts data_;
    MixedExpertCache cache_;
    std::unique_ptr<StreamOwner> owner_;
    std::vector<uint32_t> tokens_;
};

int run_scheduler_case(FaultMode mode, int marker_fd) {
    FaultTestState state;
    state.mode = mode;
    g_fault_state = &state;

    register_engine({"fault-test",
                     [](const std::filesystem::path & p) { return p == kFixture; },
                     [](const std::string &, const std::string &, uint32_t, int, const EngineOptions &) -> std::unique_ptr<Engine> {
                         return std::make_unique<FaultTestEngine>();
                     }});

    Tokenizer tok;
    tqserve::serve_options().think_open.clear();
    Model model(kFixture, "", 1024, 1);

    tqserve::ChatRequest req;
    req.prompt_ids = {1, 2, 3};
    req.max_tokens = 4;

    int rc = 0;
    {
        tqserve::Scheduler sched(tok, model, 1024);
        const auto res1 = sched.submit(req);
        if (res1.error.rfind("generation failed: ", 0) != 0) rc = 20;
        else if (!state.fault_injected.load()) rc = 21;
        else if (state.aborts.load() != 1) rc = 22;
        else if (state.split_after_abort.load()) rc = 23;
        else if (mode == FaultMode::NonStickyOom) {
            const auto res2 = sched.submit(req);
            if (!res2.error.empty() || res2.completion_tokens != 1) rc = 25;
        }
    }
    // Check context_lost() strictly after ~Scheduler() joins the engine thread (after check_cuda_context()).
    if (rc != 0) return rc;
    if (mode == FaultMode::Sticky) {
        if (!tqserve::context_lost()) return 24;
        const char ok = 'K';
        if (marker_fd >= 0 && write(marker_fd, &ok, 1) != 1) return 26;
        sleep(10);
        return 27;  // exit_after_context_lost did not exit in time
    }
    if (tqserve::context_lost()) return 28;
    return 0;
}

int scheduler_request_sticky_fault(int marker_fd) { return run_scheduler_case(FaultMode::Sticky, marker_fd); }
int scheduler_request_non_sticky_recovers(int marker_fd) { return run_scheduler_case(FaultMode::NonStickyOom, marker_fd); }

int run_forked(int (*fn)(int), bool require_marker, bool & marker_seen) {
    marker_seen = !require_marker;
    int fds[2] = {-1, -1};
    if (require_marker && pipe(fds) != 0) return -1;
    std::fflush(nullptr);
    const pid_t pid = fork();
    if (pid < 0) {
        if (fds[0] >= 0) close(fds[0]);
        if (fds[1] >= 0) close(fds[1]);
        return -1;
    }
    if (pid == 0) {
        if (fds[0] >= 0) close(fds[0]);
        int code = 99;
        try { code = fn(fds[1]); }
        catch (const std::exception & e) {
            std::fprintf(stderr, "child uncaught exception: %s\n", e.what());
            code = 98;
        }
        if (fds[1] >= 0) close(fds[1]);
        std::fflush(nullptr);
        _exit(code);
    }
    if (fds[1] >= 0) close(fds[1]);
    int st = 0;
    pid_t w = -1;
    do { w = waitpid(pid, &st, 0); } while (w < 0 && errno == EINTR);
    if (fds[0] >= 0) {
        char ch = 0;
        marker_seen = (read(fds[0], &ch, 1) == 1 && ch == 'K');
        close(fds[0]);
    }
    if (w < 0) return -1;
    if (WIFEXITED(st)) return WEXITSTATUS(st);
    if (WIFSIGNALED(st)) return 128 + WTERMSIG(st);
    return -1;
}

}  // namespace

int main() {
    bool dummy = true;
    if (run_forked(device_present, false, dummy) == 77) {
        std::puts("no CUDA device: skipped");
        return 77;
    }

    int bad = 0;
    auto check_case = [&](const char * name, int (*fn)(int), int expected_code, bool need_marker) {
        bool marker = false;
        const int code = run_forked(fn, need_marker, marker);
        if (code != expected_code || !marker) {
            std::printf("FAIL: %s status=%d (expected %d, marker=%d)\n", name, code, expected_code, int(marker));
            ++bad;
        } else {
            std::printf("PASS: %s (exit %d)\n", name, code);
        }
    };

    check_case("cache_teardown_after_sticky_fault", cache_teardown_after_sticky_fault, 0, false);
    check_case("scheduler_request_sticky_fault", scheduler_request_sticky_fault, tqserve::kContextLostStatus, true);
    check_case("scheduler_request_non_sticky_recovers", scheduler_request_non_sticky_recovers, 0, false);

    std::puts(bad ? "CUDA_TEARDOWN_FAILED" : "CUDA_TEARDOWN_OK");
    return bad ? 1 : 0;
}
