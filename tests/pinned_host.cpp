// The system refuses pinned memory in the middle of a request (WSL 2), while the expert tier holds chunks of it: the tier gives
// back what the buffer needs and the request goes on. The real host tier and the real pool of index keys (qsa_host_pool.hpp,
// where 3.8.0 stopped with "out of memory"), a fake CUDA runtime with a limit, no card.
#include "formats/kv/qsa_host_pool.hpp"
#include "experts/host_expert_tier.hpp"
#if __has_include("core/pinned_host.hpp")
#include "core/pinned_host_cuda.hpp"
#define GIVES_BACK 1
#endif

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
constexpr size_t kMb = size_t(1) << 20;
struct System {
    size_t limit = 0, pinned = 0;
    std::map<void *, size_t> live;
    int refused = 0;
    cudaError_t broken = cudaSuccess, last = cudaSuccess;  // broken: every request fails with it; last: kept until it is read, as CUDA does
    cudaError_t alloc(void ** p, size_t n) {
        *p = nullptr;
        if (broken != cudaSuccess) return last = broken;
        if (pinned + n > limit) { ++refused; return last = cudaErrorMemoryAllocation; }
        *p = std::malloc(n); live[*p] = n; pinned += n; return cudaSuccess;
    }
    void free(void * p) {
        const auto it = live.find(p);
        if (it == live.end()) throw std::logic_error("freed memory it never had");
        pinned -= it->second; live.erase(it); std::free(p);
    }
} sys;
int failures = 0;
void check(bool ok, const std::string & what) { if (!ok) { std::printf("FAIL: %s\n", what.c_str()); ++failures; } }
}  // namespace
cudaError_t CUDARTAPI cudaHostAlloc(void ** p, size_t n, unsigned) { return sys.alloc(p, n); }
cudaError_t CUDARTAPI cudaMallocHost(void ** p, size_t n) { return sys.alloc(p, n); }
cudaError_t CUDARTAPI cudaFreeHost(void * p) { if (p) sys.free(p); return cudaSuccess; }
cudaError_t CUDARTAPI cudaGetLastError(void) { return std::exchange(sys.last, cudaSuccess); }
const char * CUDARTAPI cudaGetErrorString(cudaError_t e) { return e == cudaErrorMemoryAllocation ? "out of memory" : "another fault"; }

int main() {
    using tqllm::HostExpertTier;
    // 64 experts of 256 KB on 2 layers, 4 MB of the tier fixed, 6 chunks of 2 MB (8 experts each)
    const size_t expert = kMb / 4, chunk = 2 * kMb;
    std::vector<char> base(4 * kMb);
    HostExpertTier tier(2, 64, {expert, expert}, base.data(), base.size(), [&](int l, int e, char * d) { std::memset(d, l * 64 + e, expert); }, 2, chunk, 6);
    const std::function<void()> no_fence = [] {};  // the fake copies are done at once
#if GIVES_BACK
    tqllm::ChunkLimit limit;
#endif
    const auto pin = [](size_t n) -> char * { void * p = nullptr; return cudaMallocHost(&p, n) == cudaSuccess ? static_cast<char *>(p) : nullptr; };
    const auto unpin = [](char * p) { (void) cudaFreeHost(p); };
    const auto plenty = [] { return uint64_t(1) << 40; };
    uint64_t need = 100;  // the running request's
    const auto fit = [&] {
#if GIVES_BACK
        return tqllm::fit_tier_chunks(tier, need, plenty, pin, unpin, true, limit.most(need));
#else
        return tqllm::fit_tier_chunks(tier, need, plenty, pin, unpin);
#endif
    };
#if GIVES_BACK
    auto giver = std::make_unique<tqllm::PinnedGiver>([&](size_t) {
        const size_t n = tqllm::give_back_chunk(tier, unpin); if (n) limit.refused(need, tier.attached_chunks()); return n; });
#endif
    auto & pool = tqllm_cuda::qsa_host_pool();
    const auto request = [&](size_t bytes) -> std::string {  // "" when it got its buffer
        try { float * p = pool.alloc(bytes); std::memset(p, 1, bytes); pool.put(p); pool.clear(); return ""; }
        catch (const std::exception & e) { return e.what(); }
    };

    // the limit ends under the fifth chunk: the tier takes what there is, as in 3.8.0
    sys.limit = 9 * kMb;
    check(fit() == 4 && sys.pinned == 8 * kMb, "the tier takes every chunk the system gives it");
    std::vector<int> ids{1, 2, 3, 40, 41, 63};
    tier.ensure(1, ids, no_fence); tier.unpin_all(); (void) tier.mark();  // mark: the step has submitted its copies

    check(request(kMb / 2).empty() && tier.attached_chunks() == 4, "a buffer that fits takes nothing from the tier");
    const std::string first = request(2 * kMb);
    check(first.empty(), "the refused buffer gets its memory and the request goes on, got: " + first);
#if GIVES_BACK
    check(tier.attached_chunks() == 3, "only as many chunks go as the buffer needs");
    check(cudaGetLastError() == cudaSuccess, "no error stays set once the buffer has its memory");
    sys.broken = cudaErrorInvalidValue;
    const std::string fault = request(2 * kMb);
    check(tier.attached_chunks() == 3 && fault.find("another fault") != fault.npos, "an error that is not about memory takes no chunk and keeps its name, got: " + fault);
    sys.broken = cudaSuccess; (void) cudaGetLastError();
    check(fit() == 3, "the next request does not take them again");
    need = 50; check(fit() == 4, "a smaller request takes its chunk back"); need = 100; check(fit() == 3, "a request as large as the refused one gives it up again"); check(limit.most(100) == 3 && limit.most(999) == 3 && limit.most(99) > 6, "the limit holds from the refused size on");
    {   // a finished request's buffer lies idle in the pool: it goes before the experts
        float * idle = pool.alloc(kMb); pool.put(idle); void * p = nullptr;
        check(tqllm::pin_host(&p, 3 * kMb) == cudaSuccess && tier.attached_chunks() == 3, "the pool's idle memory goes first");
        if (p) (void) cudaFreeHost(p);
        pool.clear(); if (tier.attached_chunks() < 3) { limit = {}; limit.refused(100, 3); (void) fit(); }
    }
    check(request(5 * kMb).empty() && tier.attached_chunks() == 2, "a larger buffer takes more, one chunk here");

    // the experts are still right: held ones by content, dropped ones read again
    tier.ensure(1, ids, no_fence);
    for (int id : ids) { const char * p = tier.find(1, id); check(p && p[0] == char(64 + id) && p[expert - 1] == char(64 + id), "expert " + std::to_string(id) + " after the give-back"); }
    tier.unpin_all(); (void) tier.mark();

    // every block in use by the running step: nothing goes, the request ends with a clear text
    std::vector<int> all(size_t(tier.blocks())); for (size_t i = 0; i < all.size(); ++i) all[i] = int(i);
    tier.ensure(0, all, no_fence);
    const std::string busy = request(8 * kMb);
    check(busy.rfind("out of memory", 0) == 0 && tier.attached_chunks() == 2, "a chunk in use stays, got: " + busy);
    tier.unpin_all();  // no pins, but the step's copies may still wait on the host
    check(!request(8 * kMb).empty() && tier.attached_chunks() == 2, "a chunk touched in the open step stays");
    for (int i : all) { const char * p = tier.find(0, i); check(p && p[0] == char(i), "expert " + std::to_string(i) + " of the running step"); }
    (void) tier.mark();

    // more than all chunks together: refused for good, and the next request is served
    const std::string none = request(10 * kMb);
    check(none.rfind("out of memory", 0) == 0 && none.find(" 10 MB") != none.npos && none.find("--context") != none.npos, "the text names the size and what to do, got: " + none);
    check(tier.attached_chunks() == 0, "every chunk went before it gave up");
    check(request(8 * kMb).empty() && fit() == 0, "the next request is served without chunks");
    tier.ensure(1, ids, no_fence); check(tier.find(1, 63) && tier.find(1, 63)[0] == char(127), "the fixed part of the tier still works"); tier.unpin_all();
    giver.reset();
    check(tqllm::PinnedGiver::give_back(1) == 0, "the giver is gone with its owner");
    {   // the engine goes while another thread is in its giver: it waits for the end of the call
        std::atomic<bool> in{false}, out{false};
        auto g = std::make_unique<tqllm::PinnedGiver>([&](size_t) -> size_t { in = true; std::this_thread::sleep_for(std::chrono::milliseconds(100)); out = true; return 0; });
        std::thread asks([] { (void) tqllm::PinnedGiver::give_back(1); });
        while (!in) std::this_thread::yield();
        g.reset(); check(out, "a giver goes only after the call that runs"); asks.join();
        int calls = 0;
        tqllm::PinnedGiver self([&](size_t) -> size_t { if (++calls < 5) (void) tqllm::PinnedGiver::give_back(1); return 0; });
        (void) tqllm::PinnedGiver::give_back(1); check(calls == 1, "a giver that needs pinned memory itself is not asked again");
    }
    for (bool wsl : {false, true}) check((tqllm::pin_refused_text(1000, wsl).find("WSL") != std::string::npos) == wsl && tqllm::pin_refused_text(1000, wsl).find(" 1 MB") != std::string::npos, "WSL is named only there, the size is never 0");
#endif
#if GIVES_BACK
    // the load: one block for all experts, and the tier in its place when the system refuses it (WSL 2: "out of memory
    // (fn_model.hpp:1030)", the server did not start). A block that fits but leaves nothing for the next buffers counts as refused.
    for (int k = 0; k < tier.chunks(); ++k) if (tier.attached(k)) unpin(tier.detach(k));
    sys.limit = 12 * kMb;
    check(!tqllm::pin_whole(13 * kMb, 0, pin, unpin) && !tqllm::pin_whole(11 * kMb, 2 * kMb, pin, unpin) && !sys.pinned, "a refused block leaves nothing pinned");
    char * whole = tqllm::pin_whole(11 * kMb, 0, pin, unpin); check(whole && sys.pinned == 11 * kMb, "a block that fits is kept"); unpin(whole);
    whole = tqllm::pin_whole(10 * kMb, 2 * kMb, pin, unpin); check(whole && sys.pinned == 10 * kMb, "the room beside it is only tried"); unpin(whole);
    {
        HostExpertTier t(2, 64, {expert, expert}, base.data(), base.size(), [&](int l, int e, char * d) { std::memset(d, l * 64 + e, expert); }, 2, chunk, 10);
        const int fixed = 8;  // 2 more for the RAM a long prompt leaves
        check(!tqllm::attach_fixed(t, fixed, pin, unpin) && t.attached_chunks() == 5, "the tier takes what the system gives, less one piece");
        tqllm::PinnedGiver g([&](size_t) { return tqllm::give_back_chunk(t, unpin); });
        // the start's read touches every piece; the pieces must be free to go after it
        check(warm_tier(t, {1, 1}, 64) > 0, "the tier is filled at the start");
        std::vector<void *> later;  // the MTP layer's pack, its two read buffers, a prompt's keys
        for (size_t mb : {3, 1, 1, 2}) {
            void * p = nullptr;
            check(tqllm::pin_or_give_back(mb * kMb, [&] { return cudaMallocHost(&p, mb * kMb) == cudaSuccess; }), "a buffer of the load or of a request gets its " + std::to_string(mb) + " MB");
            if (p) later.push_back(p);
        }
        check(t.attached_chunks() == 2, "the pieces that are left");
        for (void * p : later) (void) cudaFreeHost(p);
        sys.limit = 100 * kMb;
        const auto little = [] { return uint64_t(0); };
        check(tqllm::fit_tier_chunks(t, 1, plenty, pin, unpin) == 10 && tqllm::fit_tier_chunks(t, 1, little, pin, unpin, true, 99, fixed) == fixed,
              "too little RAM takes the elastic pieces only");
        for (int k = 0; k < t.chunks(); ++k) if (t.attached(k)) unpin(t.detach(k));
    }
    {   // Idle 1-chunk attach up to OS pin ceiling, refusal backoff, ChunkLimit stop (no spin), and request detach-only.
        HostExpertTier t(2, 64, {expert, expert}, base.data(), base.size(),
                         [&](int l, int e, char * d) { std::memset(d, l * 64 + e, expert); }, 2, chunk, 6);
        sys.limit = 5 * kMb;  // allows 2 chunks of 2 MB; 3rd chunk is refused
        tqllm::ChunkLimit idle_lim;
        const uint64_t idle_need = 4 * kMb;
        bool idle_climbed = false;
        auto idle_step = [&]() -> bool {
            if (!tqllm::tier_can_attach_chunk(t, idle_need, plenty(), idle_lim.most(idle_need), chunk)) return false;
            const auto fit = tqllm::fit_tier_with_backoff(t, idle_need, idle_lim, idle_climbed, plenty, pin, unpin,
                                                          true, 0, 1, chunk, true);
            return fit.after != fit.before;
        };
        check(idle_step() && t.attached_chunks() == 1, "idle slice 1 attaches 1 chunk");
        check(idle_step() && t.attached_chunks() == 2, "idle slice 2 attaches 2nd chunk");
        check(idle_step() && t.attached_chunks() == 1, "idle slice 3 hits pin cap and backs off 1 climbed chunk");
        check(!tqllm::tier_can_attach_chunk(t, idle_need, plenty(), idle_lim.most(idle_need), chunk),
              "after refusal, idle_pending turns false immediately (zero spin)");
        // Regression: idle_tier_need shrinking (5.5 GB -> 3.7 GB after warm_decode_graphs or ring growth) must not retry.
        const uint64_t big_need = uint64_t(5500) * kMb, small_need = uint64_t(3700) * kMb;
        {   // Starting at fixed = 1 chunk, OS pin cap permits 3 chunks (7 MB); climbing hits cap and backs off to fixed + 1 (2).
            HostExpertTier ts(2, 64, {expert, expert}, base.data(), base.size(),
                              [&](int l, int e, char * d) { std::memset(d, l * 64 + e, expert); }, 2, chunk, 6);
            ts.attach(0, pin(chunk));  // fixed = 1
            sys.limit = sys.pinned + 5 * kMb;  // room for 2 more chunks, refuses 3rd
            tqllm::ChunkLimit shrink_lim;
            bool shrink_climbed = false;
            const auto s1 = tqllm::fit_tier_with_backoff(ts, big_need, shrink_lim, shrink_climbed, plenty, pin, unpin,
                                                         true, 1, 1, chunk, true);
            const auto s2 = tqllm::fit_tier_with_backoff(ts, big_need, shrink_lim, shrink_climbed, plenty, pin, unpin,
                                                         true, 1, 1, chunk, true);
            const auto s3 = tqllm::fit_tier_with_backoff(ts, big_need, shrink_lim, shrink_climbed, plenty, pin, unpin,
                                                         true, 1, 1, chunk, true);
            check(!s1.refused && s1.after == 2 && !s2.refused && s2.after == 3 && s3.refused && s3.after == 2,
                  "shrink regression: cap refusal at 5.5 GB backs off to fixed + 1");
            check(!tqllm::tier_can_attach_chunk(ts, small_need, plenty(), shrink_lim.most(small_need), chunk),
                  "shrink regression: shrinking idle need 5.5 GB -> 3.7 GB stays capped (no attach/warm/refuse/detach loop)");
            for (int k = 0; k < ts.chunks(); ++k) if (ts.attached(k)) unpin(ts.detach(k));
        }
        // Existing chunk is preserved when a fresh refusal occurs without prior idle climb.
        sys.limit = 2 * kMb;  // only the 1 already-attached chunk fits; trying another refuses with !idle_climbed
        tqllm::ChunkLimit fresh_lim;
        bool fresh_climbed = false;
        const auto f_res = tqllm::fit_tier_with_backoff(t, idle_need, fresh_lim, fresh_climbed, plenty, pin, unpin,
                                                        true, 0, 1, chunk, true);
        check(f_res.refused && f_res.after == 1, "refusal without climbing preserves existing settled chunk");
        check(!tqllm::tier_can_attach_chunk(t, idle_need, plenty(), fresh_lim.most(idle_need), chunk),
              "fresh refusal also stops further idle attach attempts");
        // Non-idle fit_tier_with_backoff (idle_limit = false) preserves normal shrink-and-retry ChunkLimit semantics.
        tqllm::ChunkLimit req_lim;
        bool req_climbed = false;
        const auto r_res = tqllm::fit_tier_with_backoff(t, big_need, req_lim, req_climbed, plenty, pin, unpin,
                                                        true, 0, 1, chunk, false);
        check(r_res.refused && r_res.after == 1 && req_lim.most(big_need) == 1 && req_lim.most(small_need) > t.chunks(),
              "non-idle refusal keeps per-need ChunkLimit so smaller requests can still shrink-and-retry");
        // Request path (attach = false) never allocates pinned memory even when plenty of headroom opens up.
        sys.limit = 100 * kMb;
        int req_allocs = 0;
        check(tqllm::fit_tier_chunks(t, idle_need, plenty, [&](size_t b) { ++req_allocs; return pin(b); }, unpin, false) == 1 &&
              req_allocs == 0, "request path never pins elastic chunks synchronously");
        for (int k = 0; k < t.chunks(); ++k) if (t.attached(k)) unpin(t.detach(k));
    }
#endif
    for (int k = 0; k < tier.chunks(); ++k) if (tier.attached(k)) unpin(tier.detach(k));
    check(sys.pinned == 0, "all pinned memory came back");
    std::puts(failures ? "pinned_host: FAILED" : "pinned_host: ok");
    return failures ? 1 : 0;
}
