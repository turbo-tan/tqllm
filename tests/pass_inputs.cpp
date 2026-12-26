// The host inputs of successive passes over one stream (PassInputs and StagePair, src/core/host_staging.hpp) without a GPU: the
// CUDA calls are fakes, and a queued copy reads its host memory only when something waits for it, as a card that is still busy
// with the chunk before does. Gemma 4 and Nemotron-H filled one pinned block per pass and did not wait: every prompt chunk that
// was still queued then read the token ids and the position of a later chunk.
#include "core/host_staging.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <vector>

namespace {
struct Card {
    std::vector<std::function<void()>> work;
    size_t done = 0;
    std::map<cudaEvent_t, size_t> events;  // the work queued before the last record
    uintptr_t next = 1;
    int host_waits = 0;  // waits that found unfinished work
    void run_to(size_t end) {
        if (done < end) ++host_waits;
        while (done < end) work[done++]();
    }
} card;
const cudaStream_t kStream = reinterpret_cast<cudaStream_t>(uintptr_t(101));

int failures = 0;
void check(bool ok, const char * what) { if (!ok) { std::printf("FAIL: %s\n", what); ++failures; } }
}  // namespace

extern "C" {
cudaError_t CUDARTAPI cudaMallocHost(void ** p, size_t n) { *p = std::malloc(n); return *p ? cudaSuccess : cudaErrorMemoryAllocation; }
cudaError_t CUDARTAPI cudaHostAlloc(void ** p, size_t n, unsigned) { return cudaMallocHost(p, n); }
cudaError_t CUDARTAPI cudaFreeHost(void * p) { std::free(p); return cudaSuccess; }
cudaError_t CUDARTAPI cudaMemcpyAsync(void * d, const void * s, size_t n, cudaMemcpyKind, cudaStream_t) {
    card.work.push_back([=] { std::memcpy(d, s, n); });
    return cudaSuccess;
}
cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t) { card.run_to(card.work.size()); return cudaSuccess; }
cudaError_t CUDARTAPI cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t * e, unsigned) {
    *e = reinterpret_cast<cudaEvent_t>(card.next++);
    return cudaSuccess;
}
cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t e, cudaStream_t) { card.events[e] = card.work.size(); return cudaSuccess; }
cudaError_t CUDARTAPI cudaEventSynchronize(cudaEvent_t e) { card.run_to(card.events[e]); return cudaSuccess; }
cudaError_t CUDARTAPI cudaEventQuery(cudaEvent_t e) { return card.done < card.events[e] ? cudaErrorNotReady : cudaSuccess; }
cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
cudaError_t CUDARTAPI cudaGetLastError(void) { return cudaSuccess; }
const char * CUDARTAPI cudaGetErrorString(cudaError_t) { return "fake CUDA error"; }
}

namespace {
constexpr size_t kRows = 8, kWidth = 4;

struct Model {  // the shape of an engine: per pass a copy of ids and position, a copy of embedding rows, then the kernels
    tqllm::PassInputs inputs;
    tqllm::StagePair<uint16_t> rows;
    uint32_t d_ids[kRows]{}, d_pos = 0;
    uint16_t d_rows[kRows * kWidth]{};
    std::vector<uint32_t> cache;  // what the kernels saw: token, position and embedding row of every token
    Model() { inputs.reserve(kRows, "ids"); rows.reserve(kRows * kWidth, "rows"); }

    void forward(const uint32_t * ids, size_t n, uint32_t pos) {
        inputs.send(ids, n, pos, d_ids, &d_pos, kStream, "ids");
        uint16_t * h = rows.next(n * kWidth, "rows");
        for (size_t i = 0; i < n * kWidth; ++i) h[i] = uint16_t(ids[i / kWidth] * 10 + i % kWidth);
        (void)cudaMemcpyAsync(d_rows, h, n * kWidth * sizeof(uint16_t), cudaMemcpyHostToDevice, kStream);
        rows.sent(kStream, "rows");
        card.work.push_back([this, n] {
            for (size_t i = 0; i < n; ++i) {
                bool row_ok = true;
                for (size_t k = 0; k < kWidth; ++k) row_ok &= d_rows[i * kWidth + k] == d_ids[i] * 10 + k;
                cache.insert(cache.end(), {d_ids[i], d_pos + uint32_t(i), row_ok ? 1u : 0u});
            }
        });
    }
};

std::vector<uint32_t> expected(const std::vector<uint32_t> & prompt) {
    std::vector<uint32_t> want;
    for (size_t i = 0; i < prompt.size(); ++i) want.insert(want.end(), {prompt[i], uint32_t(i), 1u});
    return want;
}

void chunks_read_their_own_inputs() {
    card = Card{};
    std::vector<uint32_t> prompt(kRows * 5 + 3);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t(100 + i);
    Model m;
    for (size_t at = 0; at < prompt.size(); at += kRows) {
        const size_t n = std::min(kRows, prompt.size() - at);
        std::vector<uint32_t> ids(prompt.begin() + long(at), prompt.begin() + long(at + n));
        m.forward(ids.data(), n, uint32_t(at));
        ids.assign(n, 7u);  // the caller's memory may change at once
        if (at == kRows) check(card.done == 0 && card.host_waits == 0, "two chunks are queued without a wait");
        if (at == 2 * kRows) check(card.done < card.work.size() / 2, "the third chunk waits for the copies of the first, not for the stream");
    }
    (void)cudaStreamSynchronize(kStream);
    check(m.cache == expected(prompt), "every chunk sees its own tokens, position and embedding rows");
}

void decode_does_not_wait() {
    card = Card{};
    Model m;
    std::vector<uint32_t> text;
    int waits = 0;
    for (uint32_t pos = 0; pos < 6; ++pos) {
        text.push_back(500 + pos);
        m.forward(&text.back(), 1, pos);
        waits += card.host_waits;
        (void)cudaStreamSynchronize(kStream);  // the engine reads the picked token back
        card.host_waits = 0;
    }
    check(waits == 0, "a decode step after the token was read back finds nothing to wait for");
    check(m.cache == expected(text), "every step sees its own token and position");
}
}  // namespace

int main() {
    chunks_read_their_own_inputs();
    decode_does_not_wait();
    std::puts(failures ? "pass_inputs: FAIL" : "pass_inputs: PASS");
    return failures ? 1 : 0;
}
