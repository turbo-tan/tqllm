#include "cpu_moe.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace tqllm { namespace cpu {
namespace {
void pin(int core) {
#if defined(__linux__)
    if (core < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void) core;
#endif
}
inline void relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}
}  // namespace

SpinPool::SpinPool(int threads, const std::vector<int> & cores, int idle_us) : threads_(threads), idle_us_(idle_us) {
    if (threads < 1 || threads > 256) throw std::invalid_argument("SpinPool thread count");
    if (!cores.empty()) pin(cores[0]);
    for (int i = 1; i < threads; ++i)
        workers_.emplace_back([this, i, c = i < int(cores.size()) ? cores[size_t(i)] : -1] { pin(c); loop(i); });
}
SpinPool::~SpinPool() {
    stop_.store(true);
    epoch_.fetch_add(1);
    for (auto & t : workers_) t.join();
}
void SpinPool::loop(int id) {
    uint64_t seen = 0;
    for (;;) {
        auto last = std::chrono::steady_clock::now();
        int spins = 0;
        while (epoch_.load(std::memory_order_acquire) == seen) {
            relax();
            if (++spins % 4096 == 0 && std::chrono::steady_clock::now() - last > std::chrono::microseconds(idle_us_))
                std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        seen = epoch_.load(std::memory_order_acquire);
        if (stop_.load()) return;
        (*fn_)(id);
        pending_.fetch_sub(1, std::memory_order_acq_rel);
    }
}
void SpinPool::run(const std::function<void(int)> & fn) {
    fn_ = &fn;
    pending_.store(threads_ - 1, std::memory_order_release);
    epoch_.fetch_add(1, std::memory_order_acq_rel);
    fn(0);
    while (pending_.load(std::memory_order_acquire)) relax();
}

bool expert_bank_supported(const ExpertBank & b) {
    return kq_supported(b.gate_type) && kq_supported(b.up_type) && kq_supported(b.down_type) && b.hidden % 256 == 0 && b.ff % 256 == 0;
}

void expert_gate_up(const ExpertBank & bank, const Xq & xq, const int * ids, int k, float * gu, SpinPool & pool) {
    const int H = bank.hidden, F = bank.ff, total = k * 2 * F;
    // rows in chunks taken from a shared counter (a worker slowed by another process on its core takes fewer chunks
    // instead of holding the barrier); a chunk never crosses a matrix (F is a multiple of 256)
    std::atomic<int> next{0};
    pool.run([&](int) {
        for (int r; (r = next.fetch_add(kExpertChunk, std::memory_order_relaxed)) < total;) {
            const int i = r / (2 * F), which = (r / F) % 2, row = r % F, n = std::min(kExpertChunk, total - r);
            const int e = ids[i];
            const uint32_t type = which ? bank.up_type : bank.gate_type;
            const uint8_t * W = which ? bank.up + e * bank.up_bytes : bank.gate + e * bank.gate_bytes;
            kq_matvec(type, W, H, xq, row, row + n, gu + size_t(i) * 2 * F + size_t(which) * F + row);
        }
    });
}
void expert_activation(const float * gu, int F, Xq & hq) {
    std::vector<float> h(static_cast<size_t>(F));
    const float * g = gu, * u = gu + F;
    for (int j = 0; j < F; ++j) h[size_t(j)] = g[j] / (1.f + std::exp(-g[j])) * u[j];
    quantize_x(h.data(), F, hq);
}
void expert_down(const ExpertBank & bank, const Xq * hq, const int * ids, int k, float * y, SpinPool & pool) {
    const int H = bank.hidden, F = bank.ff, total = k * H;
    std::atomic<int> next{0};
    pool.run([&](int) {
        for (int r; (r = next.fetch_add(kExpertChunk, std::memory_order_relaxed)) < total;) {
            const int i = r / H, row = r % H, n = std::min(kExpertChunk, total - r);
            kq_matvec(bank.down_type, bank.down + ids[i] * bank.down_bytes, F, hq[i], row, row + n, y + size_t(i) * H + row);
        }
    });
}
void expert_combine(const float * const * y, const float * w, int k, int H, float * out) {
    for (int r = 0; r < H; ++r) {
        float sum = 0.f;
        for (int i = 0; i < k; ++i) sum += w[i] * y[i][r];
        out[r] = sum;
    }
}

namespace {
// the pairs of each expert, in pair order: order[start[e] .. start[e + 1]) (counting sort, deterministic); pairs with a
// negative id (computed elsewhere, e.g. on the card) are left out
void pairs_by_expert(const int * ids, int pairs, std::vector<int> & start, std::vector<int> & order) {
    int experts = 0;
    for (int p = 0; p < pairs; ++p) experts = std::max(experts, ids[p] + 1);
    start.assign(size_t(experts) + 1, 0);
    for (int p = 0; p < pairs; ++p) if (ids[p] >= 0) ++start[size_t(ids[p]) + 1];
    for (int e = 0; e < experts; ++e) start[size_t(e) + 1] += start[size_t(e)];
    order.resize(size_t(start.back()));
    std::vector<int> at(start.begin(), start.end() - 1);
    for (int p = 0; p < pairs; ++p) if (ids[p] >= 0) order[size_t(at[size_t(ids[p])]++)] = p;
}
}  // namespace

void expert_gate_up_batch(const ExpertBank & bank, const Xq * xq, const int * ids, int tokens, int k, float * gu, SpinPool & pool) {
    const int H = bank.hidden, F = bank.ff, pairs = tokens * k;
    std::vector<int> start, order;
    pairs_by_expert(ids, pairs, start, order);
    const int experts = int(start.size()) - 1, per = 2 * F / kExpertChunk, total = experts * per;
    // work item = (expert, 64-row chunk of [gate; up]): the chunk's rows stay in cache across the expert's tokens
    std::atomic<int> next{0};
    pool.run([&](int) {
        for (int w; (w = next.fetch_add(1, std::memory_order_relaxed)) < total;) {
            const int e = w / per, r = (w % per) * kExpertChunk, which = r / F, row = r % F;
            if (start[size_t(e)] == start[size_t(e) + 1]) continue;
            const uint32_t type = which ? bank.up_type : bank.gate_type;
            const uint8_t * W = which ? bank.up + e * bank.up_bytes : bank.gate + e * bank.gate_bytes;
            std::vector<const Xq *> xs;
            std::vector<float *> ys;
            for (int i = start[size_t(e)]; i < start[size_t(e) + 1]; ++i) {
                const int p = order[size_t(i)];
                xs.push_back(&xq[p / k]);
                ys.push_back(gu + size_t(p) * 2 * F + size_t(which) * F + row);
            }
            kq_matmul(type, W, H, xs.data(), int(xs.size()), row, row + kExpertChunk, ys.data());
        }
    });
}
void expert_activation_batch(const float * gu, int F, int pairs, Xq * hq, SpinPool & pool) {
    std::atomic<int> next{0};
    pool.run([&](int) {
        for (int p; (p = next.fetch_add(1, std::memory_order_relaxed)) < pairs;) expert_activation(gu + size_t(p) * 2 * F, F, hq[p]);
    });
}
void expert_down_batch(const ExpertBank & bank, const Xq * hq, const int * ids, int tokens, int k, float * y, SpinPool & pool) {
    const int H = bank.hidden, F = bank.ff, pairs = tokens * k;
    std::vector<int> start, order;
    pairs_by_expert(ids, pairs, start, order);
    const int experts = int(start.size()) - 1, per = H / kExpertChunk, total = experts * per;
    std::atomic<int> next{0};
    pool.run([&](int) {
        for (int w; (w = next.fetch_add(1, std::memory_order_relaxed)) < total;) {
            const int e = w / per, row = (w % per) * kExpertChunk;
            if (start[size_t(e)] == start[size_t(e) + 1]) continue;
            const uint8_t * W = bank.down + e * bank.down_bytes;
            std::vector<const Xq *> xs;
            std::vector<float *> ys;
            for (int i = start[size_t(e)]; i < start[size_t(e) + 1]; ++i) {
                const int p = order[size_t(i)];
                xs.push_back(&hq[p]);
                ys.push_back(y + size_t(p) * H + row);
            }
            kq_matmul(bank.down_type, W, F, xs.data(), int(xs.size()), row, row + kExpertChunk, ys.data());
        }
    });
}
void expert_combine_batch(const float * y, const float * w, int tokens, int k, int H, float * out, SpinPool & pool) {
    std::atomic<int> next{0};
    pool.run([&](int) {
        std::vector<const float *> ys(static_cast<size_t>(k));
        for (int t; (t = next.fetch_add(1, std::memory_order_relaxed)) < tokens;) {
            for (int i = 0; i < k; ++i) ys[size_t(i)] = y + (size_t(t) * k + i) * H;
            expert_combine(ys.data(), w + size_t(t) * k, k, H, out + size_t(t) * H);
        }
    });
}

void moe_experts(const ExpertBank & bank, const float * x, const int * ids, const float * w, int k, float * out, SpinPool & pool,
                 MoeScratch & s) {
    const int H = bank.hidden, F = bank.ff;
    quantize_x(x, H, s.xq);
    s.gu.resize(size_t(k) * 2 * F);
    expert_gate_up(bank, s.xq, ids, k, s.gu.data(), pool);
    s.hq.resize(size_t(k));
    for (int i = 0; i < k; ++i) expert_activation(s.gu.data() + size_t(i) * 2 * F, F, s.hq[size_t(i)]);
    s.y.resize(size_t(k) * H);
    expert_down(bank, s.hq.data(), ids, k, s.y.data(), pool);
    std::vector<const float *> ys(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) ys[size_t(i)] = s.y.data() + size_t(i) * H;
    expert_combine(ys.data(), w, k, H, out);
}

}}  // namespace tqllm::cpu
