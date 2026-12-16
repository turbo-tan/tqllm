// CPU decode experts beside a captured decode graph (see moe_cpu_pool.hpp).
#include "moe_cpu_pool.hpp"
#include "weight_format.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(__x86_64__)
#include <immintrin.h>
#define TQ_PAUSE() _mm_pause()
#else
#define TQ_PAUSE() std::this_thread::yield()
#endif

namespace tqllm {
namespace {
constexpr int kRows1 = 64, kRows3 = 128, kMatChunk = 8;  // gate / up and down rows per work item; multi-token kq_matmul chunk

// Dispatch `nt` activation vectors through kq_matmul (in kMatChunk batches) or per-token kq_matvec (for native aux layouts).
template <class GetX, class GetY>
void dispatch_expert_rows(const MoeCpuProj & proj, const uint8_t * W, const uint8_t * A, int cols,
                          int r0, int r1, int nt, GetX && get_x, GetY && get_y) {
    if (nt > 1 && !A) {
        const cpu::Xq * xs[kMatChunk];
        float * ys[kMatChunk];
        for (int k0 = 0; k0 < nt; k0 += kMatChunk) {
            const int m = std::min(kMatChunk, nt - k0);
            for (int j = 0; j < m; ++j) { xs[j] = get_x(k0 + j); ys[j] = get_y(k0 + j); }
            cpu::kq_matmul(proj.type, W, cols, xs, m, r0, r1, ys);
        }
        return;
    }
    for (int k = 0; k < nt; ++k) cpu::kq_matvec(proj.type, W, A, cols, *get_x(k), r0, r1, get_y(k));
}

void * mapped(size_t bytes, void ** dev) {
    void * p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped) != cudaSuccess) throw std::runtime_error("MoeCpuPool: cudaHostAlloc failed");
    std::memset(p, 0, bytes);
    if (cudaHostGetDevicePointer(dev, p, 0) != cudaSuccess) throw std::runtime_error("MoeCpuPool: no device view of mapped memory");
    return p;
}
float h2f(uint16_t h) {
    const uint32_t s = uint32_t(h & 0x8000) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            int ee = -1;
            uint32_t mm = m;
            do { ++ee; mm <<= 1; } while (!(mm & 0x400));
            f = s | (uint32_t(127 - 15 - ee) << 23) | ((mm & 0x3FF) << 13);
        }
    } else if (e == 31) f = s | 0x7F800000u | (m << 13);
    else f = s | ((e + 112) << 23) | (m << 13);
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}
uint16_t f2bf(float v) {  // round to nearest even
    uint32_t u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return uint16_t(u >> 16 | ((u & 0xFFFF) ? 0x40 : 0));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
float bf_round(float v) {
    const uint32_t u = uint32_t(f2bf(v)) << 16;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}
}  // namespace

MoeCpuPool::MoeCpuPool(int hidden, int ff, int layers) : H(hidden), F(ff), layers_(size_t(layers)) {
    if (H <= 0 || F <= 0 || H % 32 || F % 32 || H > cpu::kMoeCpuMaxHidden || F > cpu::kMoeCpuMaxFf)
        throw std::runtime_error("MoeCpuPool: hidden (<=8192) and expert width (<=4096) must be positive multiples of 32");
    req_ = static_cast<MoeCpuReq *>(mapped(sizeof(MoeCpuReq), reinterpret_cast<void **>(&req_d_)));
    dn_ = static_cast<MoeCpuDone *>(mapped(sizeof(MoeCpuDone), reinterpret_cast<void **>(&done_d_)));
    x_ = mapped(size_t(MoeCpuReq::kMaxTokens) * H * 2, &x_d_);
    out_ = mapped(size_t(MoeCpuReq::kMaxAssign) * H * 2, &out_d_);
    xq_.resize(MoeCpuReq::kMaxTokens);
    gu_.resize(size_t(MoeCpuReq::kMaxAssign) * 2 * F);
    aq_.resize(size_t(MoeCpuReq::kMaxAssign));
    slots_ = std::make_unique<PlanSlot[]>(kPlanRing);
}

MoeCpuPool::~MoeCpuPool() {
    stop_ = true;
    for (auto & t : workers_) t.join();
    for (void * p : {static_cast<void *>(req_), static_cast<void *>(dn_), x_, out_})
        if (p) cudaFreeHost(p);
}

void MoeCpuPool::set_layer(int l, uint32_t gate_type, uint32_t up_type, uint32_t down_type, std::vector<uint8_t> gate,
                           std::vector<uint8_t> up, std::vector<uint8_t> down, int experts) {
    set_layer_bytes(l, gate_type, up_type, down_type,
                    gate.data(), gate.size(), up.data(), up.size(), down.data(), down.size(), experts);
}

void MoeCpuPool::set_layer_bytes(int l, uint32_t gate_type, uint32_t up_type, uint32_t down_type,
                                 const void * gate, size_t gate_bytes, const void * up, size_t up_bytes,
                                 const void * down, size_t down_bytes, int experts) {
    const int64_t rg = cpu::kq_row_bytes(gate_type, H), rd = cpu::kq_row_bytes(down_type, F);
    if (!cpu::kq_supported(gate_type) || !cpu::kq_supported(up_type) || !cpu::kq_supported(down_type) ||
        cpu::kq_aux_row_bytes(gate_type, H) || cpu::kq_aux_row_bytes(up_type, H) || cpu::kq_aux_row_bytes(down_type, F))
        throw std::runtime_error("MoeCpuPool: set_layer takes GGUF K-quant rows");
    if (cpu::kq_row_bytes(up_type, H) != rg) throw std::runtime_error("MoeCpuPool: gate and up rows differ in size");
    if (experts < 0 || int64_t(gate_bytes) != rg * F * experts || int64_t(up_bytes) != rg * F * experts ||
        int64_t(down_bytes) != rd * H * experts)
        throw std::runtime_error("MoeCpuPool: expert bytes do not match the shapes");
    std::vector<uint8_t> own(gate_bytes + up_bytes + down_bytes);
    if (gate_bytes) std::memcpy(own.data(), gate, gate_bytes);
    if (up_bytes) std::memcpy(own.data() + gate_bytes, up, up_bytes);
    if (down_bytes) std::memcpy(own.data() + gate_bytes + up_bytes, down, down_bytes);
    std::vector<int> at(static_cast<size_t>(experts));
    for (int c = 0; c < experts; ++c) at[size_t(c)] = c;
    set_layer_view(l, {gate_type, nullptr, nullptr, rg * F, 0}, {up_type, nullptr, nullptr, rg * F, 0},
                   {down_type, nullptr, nullptr, rd * H, 0}, std::move(at));
    auto & L = layers_[size_t(l)];
    L.own = std::move(own);
    L.g.w = L.own.data(), L.u.w = L.g.w + gate_bytes, L.d.w = L.u.w + up_bytes;
}

void MoeCpuPool::set_layer_view(int l, MoeCpuProj g, MoeCpuProj u, MoeCpuProj d, std::vector<int> at) {
    if (l < 0 || l >= int(layers_.size())) throw std::runtime_error("MoeCpuPool: layer out of range");
    if (!cpu::kq_supported(g.type) || !cpu::kq_supported(u.type) || !cpu::kq_supported(d.type))
        throw std::runtime_error("MoeCpuPool: expert type has no CPU kernel");
    if ((H % cpu::kq_col_align(g.type)) != 0 || (H % cpu::kq_col_align(u.type)) != 0 || (F % cpu::kq_col_align(d.type)) != 0)
        throw std::runtime_error("MoeCpuPool: hidden / expert width does not match format block alignment");
    // per expert: gate / up F rows of H, down H rows of F, in the layout of their type
    if (g.ew != cpu::kq_row_bytes(g.type, H) * F || u.ew != cpu::kq_row_bytes(u.type, H) * F || d.ew != cpu::kq_row_bytes(d.type, F) * H ||
        g.ea != cpu::kq_aux_row_bytes(g.type, H) * F || u.ea != cpu::kq_aux_row_bytes(u.type, H) * F ||
        d.ea != cpu::kq_aux_row_bytes(d.type, F) * H)
        throw std::runtime_error("MoeCpuPool: expert strides do not match the shapes");
    for (const int a : at) if (a < 0) throw std::runtime_error("MoeCpuPool: negative stored expert");
    auto & L = layers_[size_t(l)];
    L.g = g, L.u = u, L.d = d, L.n = int(at.size()), L.at = std::move(at);
    L.own.clear();
}

void MoeCpuPool::set_swiglu_limit(int l, float limit) {
    if (l < 0 || l >= int(layers_.size())) throw std::runtime_error("MoeCpuPool: layer out of range");
    layers_[size_t(l)].swiglu_limit = limit;
}

namespace {
// the host address of a Mat's bytes (host_put hands out the device pointer of mapped pinned memory); null when the bytes
// are not in host memory
const uint8_t * host_of(const void * p) {
    if (!p) return nullptr;
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) { cudaGetLastError(); return nullptr; }
    if (a.type != cudaMemoryTypeHost || !a.hostPointer) return nullptr;
    return static_cast<const uint8_t *>(a.hostPointer);
}
}  // namespace

int MoeCpuPool::bind_host_layer(int l, const Mat & g, const Mat & u, const Mat & d, const std::vector<char> & cold) {
    const int E = int(cold.size());
    int nc = 0;
    std::vector<int> at;
    for (int e = 0; e < E; ++e) {
        if (cold[size_t(e)] == 2) at.push_back(nc);
        if (cold[size_t(e)]) ++nc;
    }
    if (at.empty()) return 0;
    for (const Mat * m : {&g, &u, &d}) {
        if (!cpu::kq_supported(m->type) || !cpu::kq_aux_row_bytes(m->type, 256)) return 0;  // native K4 / K5 / K6 only
        if (!m->fmt || m->fmt->row_bytes(m->cols) != size_t(cpu::kq_row_bytes(m->type, m->cols)) ||
            m->fmt->aux_row_bytes(m->cols) != size_t(cpu::kq_aux_row_bytes(m->type, m->cols)))
            throw std::runtime_error("MoeCpuPool: host expert layout differs from the CPU kernels'");
    }
    if (g.cols != H || u.cols != H || d.cols != F || g.rows != nc * F || u.rows != nc * F || d.rows != nc * H)
        throw std::runtime_error("MoeCpuPool: host expert set does not match the cold flags");
    auto proj = [](const Mat & m, int rows_per_expert) {
        return MoeCpuProj{m.type, host_of(m.p), host_of(m.aux), cpu::kq_row_bytes(m.type, m.cols) * rows_per_expert,
                          cpu::kq_aux_row_bytes(m.type, m.cols) * rows_per_expert};
    };
    const MoeCpuProj pg = proj(g, F), pu = proj(u, F), pd = proj(d, H);
    for (const MoeCpuProj * p : {&pg, &pu, &pd}) if (!p->w || !p->aux) return 0;
    const int n = int(at.size());
    set_layer_view(l, pg, pu, pd, std::move(at));
    return n;
}

size_t MoeCpuPool::bytes() const {
    size_t b = 0;
    for (const auto & L : layers_) b += L.own.size();
    return b;
}

size_t MoeCpuPool::view_bytes() const {
    size_t b = 0;
    for (const auto & L : layers_)
        if (L.own.empty()) b += size_t(L.n) * size_t(L.g.ew + L.g.ea + L.u.ew + L.u.ea + L.d.ew + L.d.ea);
    return b;
}

void MoeCpuPool::start(int threads) {
    if (!workers_.empty()) return;
    threads = std::max(1, threads);
    for (int i = 0; i < threads; ++i) workers_.emplace_back([this, i] { loop(i); });
}

namespace {
int64_t now_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
uint64_t tag(uint32_t seq, uint32_t n) { return (uint64_t(seq) << 32) | n; }
// the next item of job `seq` below `limit`, or false once they are all taken (or another job's counter is there)
bool claim(std::atomic<uint64_t> & c, uint32_t seq, int limit, int & item) {
    uint64_t v = c.load(std::memory_order_acquire);
    for (;;) {
        if (uint32_t(v >> 32) != seq || int(uint32_t(v)) >= limit) return false;
        if (c.compare_exchange_weak(v, v + 1, std::memory_order_acq_rel)) { item = int(uint32_t(v)); return true; }
    }
}
// until `limit` items of job `seq` are done; false when the counter moved on to another job
bool await(const std::atomic<uint64_t> & c, uint32_t seq, int limit) {
    for (;;) {
        const uint64_t v = c.load(std::memory_order_acquire);
        if (uint32_t(v >> 32) != seq) return false;
        if (int(uint32_t(v)) >= limit) return true;
        TQ_PAUSE();
    }
}
}  // namespace

void MoeCpuPool::loop(int id) {
    uint32_t seen = 0;
    auto idle0 = std::chrono::steady_clock::now();
    for (int spin = 0; !stop_.load(std::memory_order_relaxed); ++spin) {
        const uint32_t seq = id == 0 ? req_->seq : ready_.load(std::memory_order_acquire);
        if (seq != seen) {
            seen = seq;
            int64_t t0 = 0;
            if (id == 0) {
                std::atomic_thread_fence(std::memory_order_acquire);
                if (stats_every_) t0 = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
                plan_job(seq);
            }
            run_job(seq);
            if (id == 0 && stats_every_) {  // thread 0 waits for this job's done, then books it
                while (dn_->seq != seq && !stop_.load(std::memory_order_relaxed)) TQ_PAUSE();
                const int64_t td = t_done_.load(std::memory_order_acquire), prev = st_prev_done_;
                const Plan & lp = slots_[seq & (kPlanRing - 1)].plan;
                st_job_ += td - t0, st_assign_ += lp.count, st_distinct_ += lp.ne;
                if (prev && t0 - prev < 2000000) st_gap_ += t0 - prev, ++st_n_;  // within a decode step's stream of jobs
                st_prev_done_ = td;
                if (st_n_ >= stats_every_) {
                    std::fprintf(stderr, "tqllm: moe_cpu_stats: %u jobs: CPU %.1f us per job (%.2f assignments, %.2f distinct experts), "
                                 "GPU + handoff %.1f us between jobs\n", st_n_, st_job_ / 1e3 / st_n_, double(st_assign_) / st_n_,
                                 double(st_distinct_) / st_n_, st_gap_ / 1e3 / st_n_);
                    st_job_ = st_gap_ = st_assign_ = st_distinct_ = 0, st_n_ = 0;
                }
            }
            spin = 0, idle0 = std::chrono::steady_clock::now();
            continue;
        }
        TQ_PAUSE();
        // decode posts a job every few hundred microseconds; after 50 ms without one (prefill, between requests) poll slowly
        if ((spin & 1023) == 1023 && std::chrono::steady_clock::now() - idle0 > std::chrono::milliseconds(50))
            std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
}

void MoeCpuPool::plan_job(uint32_t seq) {
    // retire the last job's counters before planning the next slot
    for (int k = 0; k < 3; ++k) next_[k].store(tag(0, 0), std::memory_order_release), done_[k].store(tag(0, 0), std::memory_order_release);
    PlanSlot & sl = slots_[seq & (kPlanRing - 1)];
    sl.seq.store(0, std::memory_order_release);
    while (sl.active.load(std::memory_order_acquire) != 0 && !stop_.load(std::memory_order_relaxed)) TQ_PAUSE();
    Plan & p = sl.plan;
    p.n = req_->n, p.count = req_->count, p.layer = req_->layer, p.ne = 0;
    if (p.n < 1 || p.n > MoeCpuReq::kMaxTokens || p.count < 0 || p.count > MoeCpuReq::kMaxAssign || p.layer < 0 ||
        p.layer >= int(layers_.size()))
        p.count = 0;
    for (int a = 0; a < p.count; ++a) {
        const int e = req_->expert[a], t = req_->token[a], o = req_->asg[a];
        if (e < 0 || e >= layers_[size_t(p.layer)].n || t < 0 || t >= p.n || o < 0 || o >= MoeCpuReq::kMaxAssign) continue;
        int g = 0;
        while (g < p.ne && p.ex[g] != e) ++g;
        if (g == p.ne) p.ex[p.ne] = e, p.nt[p.ne] = 0, ++p.ne;
        if (p.nt[g] < MoeCpuReq::kMaxTokens) p.tok_of[g][p.nt[g]] = t, p.asg_of[g][p.nt[g]] = o, ++p.nt[g];
    }
    const auto * xh = static_cast<const uint16_t *>(x_);
    float xf[cpu::kMoeCpuMaxHidden];
    bool used[MoeCpuReq::kMaxTokens] = {};
    for (int g = 0; g < p.ne; ++g) for (int i = 0; i < p.nt[g]; ++i) used[p.tok_of[g][i]] = true;
    const int g_blk = p.ne > 0 && layers_[size_t(p.layer)].g.type == layers_[size_t(p.layer)].u.type
                          ? cpu::kq_act_block(layers_[size_t(p.layer)].g.type)
                          : 256;
    for (int t = 0; t < p.n; ++t) {
        if (!used[t]) continue;
        for (int j = 0; j < H; ++j) xf[j] = h2f(xh[size_t(t) * H + j]);
        cpu::quantize_x(xf, H, xq_[size_t(t)], g_blk);
    }
    const int per1_half = (F + kRows1 - 1) / kRows1;
    const int per3 = (H + kRows3 - 1) / kRows3;
    p.items1 = p.ne * (2 * per1_half);
    p.items2 = 0;
    for (int g = 0; g < p.ne; ++g) p.off[g] = p.items2, p.items2 += p.nt[g];
    p.items3 = p.ne * per3;
    sl.seq.store(seq, std::memory_order_release);
    for (int k = 0; k < 3; ++k) done_[k].store(tag(seq, 0), std::memory_order_release);
    for (int k = 0; k < 3; ++k) next_[k].store(tag(seq, 0), std::memory_order_release);
    ready_.store(seq, std::memory_order_release);
}

void MoeCpuPool::run_job(uint32_t seq) {
    PlanSlot & sl = slots_[seq & (kPlanRing - 1)];
    sl.active.fetch_add(1, std::memory_order_acq_rel);
    struct SlotRelease {
        std::atomic<int> & a;
        ~SlotRelease() { a.fetch_sub(1, std::memory_order_release); }
    } rel{sl.active};
    if (sl.seq.load(std::memory_order_acquire) != seq ||
        uint32_t(next_[0].load(std::memory_order_acquire) >> 32) != seq)
        return;  // a job this thread arrived too late for
    const Plan & p = sl.plan;
    const int items1 = p.items1, items2 = p.items2, items3 = p.items3;
    const int per1_half = (F + kRows1 - 1) / kRows1, per1 = 2 * per1_half, per3 = (H + kRows3 - 1) / kRows3;
    if (p.ne == 0) {  // nothing to compute (the GPU posts only jobs with CPU assignments): answer at once
        int i;
        if (claim(next_[2], seq, 1, i)) {
            if (stats_every_) t_done_.store(now_ns(), std::memory_order_release);
            std::atomic_thread_fence(std::memory_order_release);
            dn_->seq = seq;
            jobs_.fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }
    const Layer & L = layers_[size_t(p.layer)];
    // 1: gate and up rows of every distinct expert, reading each weight block once across multi-token hits via kq_matmul
    for (int i; claim(next_[0], seq, items1, i);) {
        const int g = i / per1, slot = i % per1;
        const bool up = slot >= per1_half;
        const int rr = (up ? slot - per1_half : slot) * kRows1;
        const int rc = std::min(kRows1, F - rr);
        const int out_off = (up ? F : 0) + rr;
        const int s = L.at[size_t(p.ex[g])];
        const MoeCpuProj & P = up ? L.u : L.g;
        const uint8_t * W = P.w + int64_t(s) * P.ew, * A = P.aux ? P.aux + int64_t(s) * P.ea : nullptr;
        dispatch_expert_rows(
            P, W, A, H, rr, rr + rc, p.nt[g],
            [&](int k) { return &xq_[size_t(p.tok_of[g][k])]; },
            [&](int k) { return gu_.data() + size_t(p.off[g] + k) * 2 * F + out_off; });
        done_[0].fetch_add(1, std::memory_order_acq_rel);
    }
    if (!await(done_[0], seq, items1)) return;
    // 2: SwiGLU (inputs and result rounded to bf16 as the GPU's expert path rounds them, with optional DS41 clamp)
    const int d_blk = cpu::kq_act_block(L.d.type);
    const float limit = L.swiglu_limit;
    for (int i; claim(next_[1], seq, items2, i);) {
        int g = 0, k = i;
        while (k >= p.nt[g]) k -= p.nt[g], ++g;
        const float * gu = gu_.data() + size_t(i) * 2 * F;
        float a[cpu::kMoeCpuMaxFf];
        for (int j = 0; j < F; ++j) {
            float gv = bf_round(gu[j]), uv = bf_round(gu[F + j]);
            if (limit > 1e-6f) {
                gv = std::min(gv, limit);
                uv = std::clamp(uv, -limit, limit);
            }
            a[j] = bf_round(gv / (1.f + std::exp(-gv)) * uv);
        }
        cpu::quantize_x(a, F, aq_[size_t(i)], d_blk);
        done_[1].fetch_add(1, std::memory_order_acq_rel);
    }
    if (!await(done_[1], seq, items2)) return;
    // 3: down rows, written as bf16 rows of the expert output at each assignment's row
    auto * out = static_cast<uint16_t *>(out_);
    for (int i; claim(next_[2], seq, items3, i);) {
        const int g = i / per3, r0 = (i % per3) * kRows3, rc = std::min(kRows3, H - r0), s = L.at[size_t(p.ex[g])];
        const uint8_t * W = L.d.w + int64_t(s) * L.d.ew, * A = L.d.aux ? L.d.aux + int64_t(s) * L.d.ea : nullptr;
        const int nt = p.nt[g];
        float ybuf[MoeCpuReq::kMaxTokens][kRows3];
        dispatch_expert_rows(
            L.d, W, A, F, r0, r0 + rc, nt,
            [&](int k) { return &aq_[size_t(p.off[g] + k)]; },
            [&](int k) { return ybuf[k]; });
        for (int k = 0; k < nt; ++k) {
            uint16_t * row = out + size_t(p.asg_of[g][k]) * H + r0;
            for (int c = 0; c < rc; ++c) row[c] = f2bf(ybuf[k][c]);
        }
        const uint64_t prev = done_[2].fetch_add(1, std::memory_order_acq_rel);
        if (uint32_t(prev >> 32) == seq && int(uint32_t(prev)) + 1 == items3) {
            if (stats_every_) t_done_.store(now_ns(), std::memory_order_release);
            std::atomic_thread_fence(std::memory_order_release);
            dn_->seq = seq;
            jobs_.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

}  // namespace tqllm
