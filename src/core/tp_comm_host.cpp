#include "tp_comm_internal.hpp"
#include "tp_comm_rules.hpp"
#include "ctl_star.hpp"
#include "platform/sock.hpp"

// Multi-process TpComm entry point and host-TCP transport: ranks negotiate over CtlStar and use NCCL when all ranks share
// one NCCL version, else pass device data through pinned host memory over TCP.
// Each op stays ordered on its CUDA stream and can be captured in a graph: a send copies device -> pinned staging, then a
// host callback writes the bytes to the peer's data link; a recv's host callback takes the next bytes the link delivered
// into staging, then a copy moves them to the device. A reader thread per link drains the socket into a bounded packed queue
// so a faster upstream rank gets TCP backpressure instead of accumulating gigabytes of unread prefill activations in host RAM.
// Balanced group_begin() / group_end() calls buffer P2P ops and schedule them in bounded <= kStage send/recv rounds across all
// peers (coalescing consecutive same-stream buffers per round), guaranteeing deadlock-free duplex progress for any size/order.
// Layer split moves one hidden state per step (a few KB per column); a prefill chunk tens of MB.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <list>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

#ifndef TQLLM_COMMIT
#define TQLLM_COMMIT "dev"
#endif

namespace tqllm {
namespace {
constexpr size_t kStage = size_t(64) << 20;      // pinned staging per link and direction; larger messages go in pieces
constexpr size_t kRecvChunk = size_t(1) << 20;   // pooled socket read buffer; avoids per-recv mmap/zero-init/munmap
constexpr size_t kMaxFreeChunks = 4;             // retained pooled chunks per link across bursts
// Bound per-link receive backlog so a faster upstream rank gets TCP backpressure instead of flooding host RAM during
// asymmetric prefill. At least (kStage / kRecvChunk) + 2 chunks are needed to guarantee >= kStage unread bytes when front
// and back chunks are partially used; +8 (6 MiB above the +2 minimum) keeps reader/consumer overlap stall-free.
constexpr size_t kMaxQueuedChunks = (kStage / kRecvChunk) + 8;
// 8 MiB slices keep per-rank reduction scratch small (two temporary 8 MiB CPU buffers per callback) while staying well
// below the bounded per-link queue capacity across world = 2..8.
constexpr size_t kReduceSlice = size_t(8) << 20;
static_assert(kStage % kRecvChunk == 0);
static_assert(kMaxQueuedChunks >= (kStage / kRecvChunk) + 2);
static_assert(kReduceSlice > 0 && kReduceSlice % sizeof(float) == 0 && kReduceSlice <= kStage);

void cck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("tp: ") + what + ": " + cudaGetErrorString(e));
}
void write_all(sock::fd_t fd, const void * p, size_t n) {
    auto * c = static_cast<const char *>(p);
    while (n) {
        const std::ptrdiff_t k = sock::send_some(fd, c, n);
        if (k <= 0) throw std::runtime_error("tp: data link closed");
        c += k; n -= size_t(k);
    }
}
void read_all(sock::fd_t fd, void * p, size_t n) {
    auto * c = static_cast<char *>(p);
    while (n) {
        const std::ptrdiff_t k = sock::recv_some(fd, c, n);
        if (k <= 0) throw std::runtime_error("tp: data link closed");
        c += k; n -= size_t(k);
    }
}

// one TCP connection to one other rank: bytes written in call order, received bytes queued by a reader thread
struct Link {
    struct Chunk {
        std::unique_ptr<char[]> data;
        size_t len = 0;
    };
    sock::fd_t fd = sock::kBad;
    char * out = nullptr;  // pinned staging, device -> host -> socket
    char * in = nullptr;   // pinned staging, socket -> host -> device
    cudaEvent_t out_ev = nullptr;       // eager staging fence (never altered by graph capture)
    cudaEvent_t in_ev = nullptr;
    cudaStream_t out_stream = nullptr;
    cudaStream_t in_stream = nullptr;
    bool out_ev_valid = false;
    bool in_ev_valid = false;
    cudaEvent_t cap_out_ev = nullptr;   // intra-capture staging fence (scoped to cap_*_id)
    cudaEvent_t cap_in_ev = nullptr;
    unsigned long long cap_out_id = 0;
    unsigned long long cap_in_id = 0;
    cudaStream_t cap_out_stream = nullptr;
    cudaStream_t cap_in_stream = nullptr;
    std::mutex m;
    std::condition_variable cv;
    std::condition_variable space_cv;
    std::deque<Chunk> q;  // received blocks, not yet taken (the first one from offset `head`)
    std::vector<std::unique_ptr<char[]>> free_chunks;  // recycled read buffers (no zero-init / munmap on hot path)
    size_t head = 0;
    bool closed = false;
    std::thread reader;
    std::function<void()> on_fatal;

    Link() = default;
    Link(const Link &) = delete;
    Link & operator=(const Link &) = delete;

    void close_io() noexcept {
        if (fd != sock::kBad) sock::shutdown(fd);
        {
            std::lock_guard<std::mutex> g(m);
            closed = true;
        }
        cv.notify_all();
        space_cv.notify_all();
    }

    void stop_reader() noexcept {
        close_io();
        if (reader.joinable()) reader.join();
    }

    ~Link() {
        stop_reader();
        if (fd != sock::kBad) { sock::close(fd); fd = sock::kBad; }
        if (out_ev) (void)cudaEventDestroy(out_ev);
        if (in_ev) (void)cudaEventDestroy(in_ev);
        if (cap_out_ev) (void)cudaEventDestroy(cap_out_ev);
        if (cap_in_ev) (void)cudaEventDestroy(cap_in_ev);
        if (out) (void)cudaFreeHost(out);
        if (in) (void)cudaFreeHost(in);
    }

    void start() {
        free_chunks.reserve(kMaxFreeChunks);
        reader = std::thread([this] {
            try {
                std::unique_ptr<char[]> buf;
                for (;;) {
                    size_t want = kRecvChunk;
                    {
                        std::unique_lock<std::mutex> g(m);
                        space_cv.wait(g, [&] { return closed || q.size() < kMaxQueuedChunks; });
                        if (closed) return;
                        if (!q.empty() && q.back().len < kRecvChunk) want = kRecvChunk - q.back().len;
                        if (!buf && !free_chunks.empty()) {
                            buf = std::move(free_chunks.back());
                            free_chunks.pop_back();
                        }
                    }
                    if (!buf) buf.reset(new char[kRecvChunk]);
                    const std::ptrdiff_t k = sock::recv_some(fd, buf.get(), want);
                    std::lock_guard<std::mutex> g(m);
                    if (k <= 0) { closed = true; cv.notify_all(); return; }
                    if (closed) return;
                    // Pack short TCP reads into the tail chunk so every non-tail chunk is full (no wasted chunk slack);
                    // requesting `want = kRecvChunk - q.back().len` realigns to full zero-copy pushes in one read.
                    size_t packed = 0;
                    if (!q.empty() && q.back().len < kRecvChunk) {
                        packed = std::min(size_t(k), kRecvChunk - q.back().len);
                        std::memcpy(q.back().data.get() + q.back().len, buf.get(), packed);
                        q.back().len += packed;
                    }
                    if (packed < size_t(k)) {
                        const size_t rem = size_t(k) - packed;
                        if (packed > 0) std::memmove(buf.get(), buf.get() + packed, rem);
                        q.push_back(Chunk{std::move(buf), rem});
                    }
                    cv.notify_all();
                }
            } catch (...) {
                {
                    std::lock_guard<std::mutex> g(m);
                    closed = true;
                }
                cv.notify_all();
                if (on_fatal) on_fatal();
            }
        });
    }
    // the next n received bytes into dst; false if the peer went away first
    bool take(char * dst, size_t n) {
        std::unique_ptr<char[]> discard;  // destroyed after g unlocks so munmap never runs under m
        std::unique_lock<std::mutex> g(m);
        while (n) {
            cv.wait(g, [&] { return !q.empty() || closed; });
            if (q.empty()) return false;
            Chunk & b = q.front();
            const size_t avail = b.len - head;
            if (n >= avail) {
                const size_t off = head;
                std::unique_ptr<char[]> owned = std::move(b.data);
                const bool was_full = q.size() >= kMaxQueuedChunks;
                q.pop_front();
                head = 0;
                g.unlock();
                if (was_full) space_cv.notify_one();
                discard.reset();
                std::memcpy(dst, owned.get() + off, avail);
                dst += avail; n -= avail;
                g.lock();
                if (free_chunks.size() < kMaxFreeChunks) free_chunks.push_back(std::move(owned));
                else discard = std::move(owned);
            } else {
                std::memcpy(dst, b.data.get() + head, n);
                head += n;
                n = 0;
            }
        }
        return true;
    }
};

class HostTransport;

// what a host callback does; kept alive as long as a captured graph may replay it
struct Op {
    enum Kind { kSend, kRecv, kReduce } kind;
    Link * link = nullptr;
    size_t bytes = 0;
    HostTransport * owner = nullptr;
    // kReduce: the rank's own pinned buffer (`own`), overwritten in place with the rank-ordered sum
    float * own = nullptr;
    bool once = true;  // not captured: freed by the callback
};

class HostTransport final : public TpComm::Transport {
public:
    HostTransport(int rank, int world, const std::string & peer, std::unique_ptr<CtlStar> ctl_in)
        : rank_(rank), world_(world), ctl(std::move(ctl_in)) {
        // Every rank opens a listener after agreeing on the protocol, then exchanges addresses on the control star.
        struct DataListener {
            sock::fd_t fd = sock::tcp();
            void close() { sock::close(fd); fd = sock::kBad; }
            ~DataListener() { close(); }
        } listener;
        if (listener.fd == sock::kBad || !sock::bind_listen(listener.fd, 0, world))
            throw std::runtime_error("tp: cannot open a data port");
        struct Where { char ip[64]; int32_t port; };
        Where mine{}; mine.port = sock::local_port(listener.fd);
        std::vector<Where> all(static_cast<size_t>(world));
        ctl->all_gather(&mine, all.data(), sizeof mine);
        if (rank == 0) {  // the address each rank reached rank 0 from; rank 0 itself: the address the others used
            std::vector<Where> fixed = all;
            for (int r = 1; r < world; ++r) std::strncpy(fixed[size_t(r)].ip, ctl->peer_ip(r).c_str(), sizeof fixed[0].ip - 1);
            ctl->fan_out(fixed.data(), fixed.size() * sizeof(Where));
            all = fixed;
        } else {
            ctl->recv(0, all.data(), all.size() * sizeof(Where));
            std::strncpy(all[0].ip, peer.c_str(), sizeof all[0].ip - 1);
        }
        // links: the higher rank connects to the lower one and names itself
        link.resize(size_t(world));
        group_send_.resize(size_t(world));
        group_recv_.resize(size_t(world));
        for (int r = 0; r < rank; ++r) {
            const sock::fd_t fd = sock::tcp();
            std::string ip = all[size_t(r)].ip;
            if (r == 0 && ip.empty()) ip = peer;
            bool ok = false;
            for (int tries = 0; tries < 600 && !(ok = sock::connect(fd, ip, all[size_t(r)].port)); ++tries)
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if (!ok) { sock::close(fd); throw std::runtime_error("tp: cannot open the data link to rank " + std::to_string(r) + " at " + ip); }
            sock::nodelay(fd);
            const int32_t me = rank;
            write_all(fd, &me, sizeof me);
            link[size_t(r)] = std::make_unique<Link>();
            link[size_t(r)]->fd = fd;
        }
        for (int got = rank + 1; got < world; ++got) {
            const sock::fd_t fd = sock::accept(listener.fd);
            if (fd == sock::kBad) throw std::runtime_error("tp: data link accept failed");
            sock::nodelay(fd);
            int32_t who = -1;
            read_all(fd, &who, sizeof who);
            if (who <= rank || who >= world || link[size_t(who)]) { sock::close(fd); throw std::runtime_error("tp: bad data link handshake"); }
            link[size_t(who)] = std::make_unique<Link>();
            link[size_t(who)]->fd = fd;
        }
        listener.close();
        for (auto & l : link)
            if (l) {
                void * a = nullptr; void * b = nullptr;
                cck(cudaHostAlloc(&a, kStage, cudaHostAllocPortable), "pinned staging");
                l->out = static_cast<char *>(a);
                cck(cudaHostAlloc(&b, kStage, cudaHostAllocPortable), "pinned staging");
                l->in = static_cast<char *>(b);
                cck(cudaEventCreateWithFlags(&l->out_ev, cudaEventDisableTiming), "staging event");
                cck(cudaEventCreateWithFlags(&l->in_ev, cudaEventDisableTiming), "staging event");
                cck(cudaEventCreateWithFlags(&l->cap_out_ev, cudaEventDisableTiming), "captured staging event");
                cck(cudaEventCreateWithFlags(&l->cap_in_ev, cudaEventDisableTiming), "captured staging event");
                l->on_fatal = [this] { abort_transport(); };
            }
        try {
            for (auto & l : link) if (l) l->start();
            watchdog = std::thread([this] {
                const std::vector<std::intptr_t> fds = ctl->fds();
                while (!stop.load()) {
                    if (!sock::hung_up(fds.data(), fds.size(), 100) || stop.load()) continue;
                    std::fprintf(stderr, "tp: a rank went away\n");
                    abort_transport();
                    return;
                }
            });
        } catch (...) {
            stop_threads();
            throw;
        }
    }

    struct RedBuf {
        float * own = nullptr;
        size_t cap = 0;
        bool captured = false;

        RedBuf() = default;
        RedBuf(const RedBuf &) = delete;
        RedBuf & operator=(const RedBuf &) = delete;
        RedBuf(RedBuf && o) noexcept : own(o.own), cap(o.cap), captured(o.captured) {
            o.own = nullptr; o.cap = 0; o.captured = false;
        }
        RedBuf & operator=(RedBuf && o) noexcept {
            if (this != &o) {
                reset();
                own = o.own; cap = o.cap; captured = o.captured;
                o.own = nullptr; o.cap = 0; o.captured = false;
            }
            return *this;
        }
        void reset() noexcept {
            if (own) { (void)cudaFreeHost(own); own = nullptr; }
            cap = 0;
            captured = false;
        }
        ~RedBuf() { reset(); }
    };

    static constexpr int kCleanBarrierTimeoutMs = 5000;
    static constexpr int kCallbackDrainTimeoutMs = 1000;

    ~HostTransport() override {
        const TpTeardownAction action = choose_nccl_teardown(
            aborted.load(), clean_stop_.load(), std::uncaught_exceptions(), uncaught_at_ctor_);
        if (action == TpTeardownAction::Destroy) {
            stop = true;
            if (watchdog.joinable()) watchdog.join();
            if (ctl && !aborted.load()) {
                (void)ctl->wait_clean_barrier(1, kCleanBarrierTimeoutMs, &aborted);
            }
            for (auto & l : link) if (l) l->stop_reader();
        } else {
            stop_threads(/*abort_peers=*/true);
        }
        // Prevent any late callback from traversing `link`/`ctl`, then drain in-flight callbacks before freeing links/staging.
        {
            std::unique_lock<std::mutex> g(teardown_m_);
            torn_down_ = true;
            cb_cv_.wait_for(g, std::chrono::milliseconds(kCallbackDrainTimeoutMs), [&] { return active_cbs_.load() == 0; });
        }
        link.clear();
        red_.reset();
        retired_red_.clear();
    }

    void stop_threads(bool abort_peers = false) noexcept {
        stop = true;
        if (abort_peers) abort_transport();
        if (watchdog.joinable()) watchdog.join();
        for (auto & l : link) if (l) l->stop_reader();
    }

    void abort_transport() noexcept {
        aborted = true;
        std::lock_guard<std::mutex> g(teardown_m_);
        if (torn_down_) return;
        if (ctl) ctl->shutdown_all();
        for (auto & l : link) {
            if (l) l->close_io();
        }
    }

    void live() const { if (aborted) throw std::runtime_error("tp: another rank went away"); }
    Link & to(int peer) const {
        if (peer < 0 || size_t(peer) >= link.size() || !link[size_t(peer)])
            throw std::logic_error("tp: no data link to rank " + std::to_string(peer));
        return *link[size_t(peer)];
    }

    static void CUDART_CB run(void * p) {
        auto * op = static_cast<Op *>(p);
        HostTransport & self = *op->owner;
        self.active_cbs_.fetch_add(1, std::memory_order_acq_rel);
        struct CbGuard {
            HostTransport & t;
            ~CbGuard() {
                std::lock_guard<std::mutex> g(t.teardown_m_);
                if (t.active_cbs_.fetch_sub(1, std::memory_order_acq_rel) == 1 && t.torn_down_) t.cb_cv_.notify_all();
            }
        } cb_guard{self};
        auto fail = [&](const char * msg) noexcept {
            std::fprintf(stderr, "tp: host link %s failed: %s\n",
                         op->kind == Op::kSend ? "send" : op->kind == Op::kRecv ? "recv" : "all-reduce", msg);
            self.abort_transport();
            if (op->kind == Op::kRecv && op->link) std::memset(op->link->in, 0, op->bytes);
        };
        try {
            if (self.aborted.load()) throw std::runtime_error("dead");
            if (op->kind == Op::kSend) {
                write_all(op->link->fd, op->link->out, op->bytes);
            } else if (op->kind == Op::kRecv) {
                if (!op->link->take(op->link->in, op->bytes)) throw std::runtime_error("closed");
            } else {
                const size_t total_floats = op->bytes / sizeof(float);
                const size_t slice_floats = kReduceSlice / sizeof(float);
                const size_t buf_floats = std::min(slice_floats, total_floats);
                std::unique_ptr<float[]> scratch(new float[2u * buf_floats]);
                float * got = scratch.get();
                float * sum = got + buf_floats;
                for (size_t off_f = 0; off_f < total_floats; off_f += slice_floats) {
                    const size_t nf = std::min(slice_floats, total_floats - off_f);
                    const size_t nb = nf * sizeof(float);
                    for (const auto & l : self.link) if (l) write_all(l->fd, op->own + off_f, nb);
                    // sum in rank order on every rank, so every rank gets the same bits
                    std::memset(sum, 0, nb);
                    for (int r = 0; r < self.world_; ++r) {
                        const float * src = op->own + off_f;
                        if (r != self.rank_) {
                            if (!self.link[size_t(r)]->take(reinterpret_cast<char *>(got), nb))
                                throw std::runtime_error("closed");
                            src = got;
                        }
                        for (size_t i = 0; i < nf; ++i) sum[i] += src[i];
                    }
                    std::memcpy(op->own + off_f, sum, nb);
                }
            }
        } catch (const std::exception & e) {
            fail(e.what());
        } catch (...) {
            fail("unknown error");
        }
        if (op->once) delete op;
    }

    // queue op's host callback on s; a captured op is kept for the graph's lifetime
    void launch(std::unique_ptr<Op> op, cudaStream_t s, bool capturing) {
        op->owner = this;
        op->once = !capturing;
        Op * raw = op.get();
        cck(cudaLaunchHostFunc(s, &HostTransport::run, raw), "host callback");
        if (capturing) {
            std::lock_guard<std::mutex> g(ops_m);
            kept.push_back(std::move(op));
        } else {
            (void)op.release();
        }
    }

    struct PendingSlice {
        char * buf = nullptr;
        size_t bytes = 0;
        cudaStream_t stream = nullptr;
    };

    struct BatchSlice {
        char * buf = nullptr;
        size_t bytes = 0;
    };

    struct PeerQueue {
        std::vector<PendingSlice> ops;
        size_t head = 0;
        void clear() noexcept { ops.clear(); head = 0; }
        bool empty() const noexcept { return head >= ops.size(); }
    };

    struct CaptureState {
        bool active = false;
        unsigned long long id = 0;
    };

    CaptureState capture_info(cudaStream_t s) const {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        unsigned long long cid = 0;
        cck(cudaStreamGetCaptureInfo(s, &cs, &cid), "capture status");
        return {cs != cudaStreamCaptureStatusNone, cid};
    }

    void launch_link_op(Op::Kind kind, Link & l, size_t bytes, cudaStream_t s, bool capturing) {
        auto op = std::make_unique<Op>();
        op->kind = kind;
        op->link = &l;
        op->bytes = bytes;
        launch(std::move(op), s, capturing);
    }

    void reset_group_state(bool mark_dead) noexcept {
        group_depth_ = 0;
        group_submitted_ = false;
        group_has_ops_ = false;
        for (auto & q : group_send_) q.clear();
        for (auto & q : group_recv_) q.clear();
        batch_buf_.clear();
        if (mark_dead) abort_transport();
    }

    void fence_staging_in(Link & l, bool is_send, cudaStream_t s, CaptureState cap) const {
        if (cap.active) {
            cudaEvent_t cev = is_send ? l.cap_out_ev : l.cap_in_ev;
            const unsigned long long cid = is_send ? l.cap_out_id : l.cap_in_id;
            cudaStream_t cs = is_send ? l.cap_out_stream : l.cap_in_stream;
            if (cev && cid == cap.id && cs != s) {
                cck(cudaStreamWaitEvent(s, cev, 0), "captured staging event wait");
            }
            return;  // never alter eager fence state during graph capture
        }
        cudaEvent_t ev = is_send ? l.out_ev : l.in_ev;
        cudaStream_t last_s = is_send ? l.out_stream : l.in_stream;
        const bool ev_valid = is_send ? l.out_ev_valid : l.in_ev_valid;
        if (ev_valid && last_s != s) {
            cck(cudaStreamWaitEvent(s, ev, 0), "staging event wait");
        }
    }

    void fence_link_both(Link & l, cudaStream_t s, CaptureState cap) const {
        fence_staging_in(l, true, s, cap);
        fence_staging_in(l, false, s, cap);
    }

    void record_staging_out(Link & l, bool is_send, cudaStream_t s, CaptureState cap) const {
        if (cap.active) {
            cudaEvent_t cev = is_send ? l.cap_out_ev : l.cap_in_ev;
            unsigned long long & cid = is_send ? l.cap_out_id : l.cap_in_id;
            cudaStream_t & cs = is_send ? l.cap_out_stream : l.cap_in_stream;
            cck(cudaEventRecord(cev, s), "captured staging event record");
            cid = cap.id;
            cs = s;
            return;  // never alter eager fence state during graph capture
        }
        cudaEvent_t ev = is_send ? l.out_ev : l.in_ev;
        cudaStream_t & last_s = is_send ? l.out_stream : l.in_stream;
        bool & ev_valid = is_send ? l.out_ev_valid : l.in_ev_valid;
        cck(cudaEventRecord(ev, s), "staging event record");
        last_s = s;
        ev_valid = true;
    }

    // Schedule buffered grouped P2P ops in bounded <= kStage send/recv rounds per peer so bidirectional and cyclic
    // exchanges of arbitrary size and buffer splitting make guaranteed progress under bounded receive queues.
    void flush_group() {
        if (!group_has_ops_) return;
        group_has_ops_ = false;
        bool submitted = false;
        try {
            live();
            // Detect whether this group spans multiple CUDA streams so multi-peer rounds add cross-peer round barriers
            // (zero overhead on the common single-stream fast path).
            bool multi_stream = false;
            bool seen_stream = false;
            cudaStream_t first_stream = nullptr;
            auto scan_streams = [&](const std::vector<PeerQueue> & qs) {
                for (const auto & q : qs) {
                    for (size_t i = q.head; i < q.ops.size(); ++i) {
                        if (!seen_stream) { first_stream = q.ops[i].stream; seen_stream = true; }
                        else if (q.ops[i].stream != first_stream) { multi_stream = true; return; }
                    }
                }
            };
            scan_streams(group_send_);
            if (!multi_stream) scan_streams(group_recv_);

            uint32_t prev_recvd_mask = 0;
            uint32_t round_sent_mask = 0;
            auto drain_round = [&](bool is_send, int peer, PeerQueue & q) -> bool {
                if (q.empty()) return false;
                Link & l = to(peer);
                size_t budget = kStage;
                while (budget > 0 && !q.empty()) {
                    cudaStream_t bs = q.ops[q.head].stream;
                    const CaptureState cap = capture_info(bs);
                    batch_buf_.clear();
                    size_t batch_bytes = 0;
                    while (budget > 0 && !q.empty() && q.ops[q.head].stream == bs) {
                        PendingSlice & cur = q.ops[q.head];
                        const size_t take = std::min(cur.bytes, budget);
                        batch_buf_.push_back({cur.buf, take});
                        batch_bytes += take;
                        budget -= take;
                        if (take == cur.bytes) {
                            ++q.head;
                        } else {
                            cur.buf += take;
                            cur.bytes -= take;
                        }
                    }
                    submitted = true;
                    if (group_depth_ > 0) group_submitted_ = true;
                    fence_link_both(l, bs, cap);
                    if (multi_stream) {
                        // Cross-peer round ordering: recv phase waits for all send-phase peers of this round, and next
                        // round's send phase waits for all recv-phase peers of the previous round (deadlock-free rings).
                        const uint32_t wait_mask = is_send ? prev_recvd_mask : round_sent_mask;
                        for (int p = 0; p < world_; ++p) {
                            if (p != peer && (wait_mask & (1u << p)) && link[size_t(p)])
                                fence_staging_in(*link[size_t(p)], !is_send, bs, cap);
                        }
                    }
                    if (is_send) {
                        size_t off = 0;
                        for (const auto & it : batch_buf_) {
                            cck(cudaMemcpyAsync(l.out + off, it.buf, it.bytes, cudaMemcpyDeviceToHost, bs), "send copy");
                            off += it.bytes;
                        }
                        launch_link_op(Op::kSend, l, batch_bytes, bs, cap.active);
                        record_staging_out(l, true, bs, cap);
                    } else {
                        launch_link_op(Op::kRecv, l, batch_bytes, bs, cap.active);
                        size_t off = 0;
                        for (const auto & it : batch_buf_) {
                            cck(cudaMemcpyAsync(it.buf, l.in + off, it.bytes, cudaMemcpyHostToDevice, bs), "recv copy");
                            off += it.bytes;
                        }
                        record_staging_out(l, false, bs, cap);
                    }
                }
                return true;
            };
            for (;;) {
                round_sent_mask = 0;
                uint32_t round_recvd_mask = 0;
                for (int r = 0; r < world_; ++r)
                    if (drain_round(true, r, group_send_[size_t(r)])) round_sent_mask |= (1u << r);
                for (int r = 0; r < world_; ++r)
                    if (drain_round(false, r, group_recv_[size_t(r)])) round_recvd_mask |= (1u << r);
                if (!round_sent_mask && !round_recvd_mask) break;
                prev_recvd_mask = round_recvd_mask;
            }
            for (auto & q : group_send_) q.clear();
            for (auto & q : group_recv_) q.clear();
        } catch (...) {
            reset_group_state(/*mark_dead=*/group_submitted_ || submitted);
            throw;
        }
    }

    void queue_or_run(bool is_send, void * buf, size_t bytes, int peer, cudaStream_t s) {
        bool submitted = false;
        try {
            live();
            Link & l = to(peer);
            if (!bytes) return;
            if (group_depth_ > 0) {
                auto & q = (is_send ? group_send_ : group_recv_)[size_t(peer)];
                q.ops.push_back({static_cast<char *>(buf), bytes, s});
                group_has_ops_ = true;
                return;
            }
            const CaptureState cap = capture_info(s);
            submitted = true;
            fence_link_both(l, s, cap);
            for (size_t off = 0; off < bytes; off += kStage) {  // stream order keeps the staging free between pieces
                const size_t n = std::min(kStage, bytes - off);
                if (is_send) {
                    cck(cudaMemcpyAsync(l.out, static_cast<const char *>(buf) + off, n, cudaMemcpyDeviceToHost, s), "send copy");
                    launch_link_op(Op::kSend, l, n, s, cap.active);
                } else {
                    launch_link_op(Op::kRecv, l, n, s, cap.active);
                    cck(cudaMemcpyAsync(static_cast<char *>(buf) + off, l.in, n, cudaMemcpyHostToDevice, s), "recv copy");
                }
            }
            record_staging_out(l, is_send, s, cap);
        } catch (...) {
            reset_group_state(/*mark_dead=*/group_submitted_ || submitted);
            throw;
        }
    }

    // Opposite-direction transfers larger than the bounded receive queue must use group_begin()/group_end() (as in NCCL).
    void send(const void * buf, size_t bytes, int peer, cudaStream_t s) override {
        queue_or_run(true, const_cast<void *>(buf), bytes, peer, s);
    }

    void recv(void * buf, size_t bytes, int peer, cudaStream_t s) override {
        queue_or_run(false, buf, bytes, peer, s);
    }

    void broadcast(void * buf, size_t bytes, int root, cudaStream_t s) override {
        if (rank_ == root) { for (int r = 0; r < world_; ++r) if (r != root) send(buf, bytes, r, s); }
        else recv(buf, bytes, root, s);
    }

    void all_gather(const void * sendp, void * recvp, size_t bytes, cudaStream_t s) override {
        try {
            live();
            if (!bytes) return;
            flush_group();
            const auto * in = static_cast<const char *>(sendp);
            auto * out = static_cast<char *>(recvp);
            if (out + size_t(rank_) * bytes != in) {
                cck(cudaMemcpyAsync(out + size_t(rank_) * bytes, in, bytes, cudaMemcpyDeviceToDevice, s), "all-gather own");
            }
            for (int r = 0; r < world_; ++r) {
                if (r == rank_) continue;
                group_send_[size_t(r)].ops.push_back({const_cast<char *>(in), bytes, s});
                group_recv_[size_t(r)].ops.push_back({out + size_t(r) * bytes, bytes, s});
            }
            group_has_ops_ = (world_ > 1);
            flush_group();
        } catch (...) {
            reset_group_state(/*mark_dead=*/group_submitted_);
            throw;
        }
    }

    void all_reduce_sum(float * x, size_t n, cudaStream_t s) override {
        bool submitted = false;
        try {
            live();
            if (!n) return;
            const CaptureState cap = capture_info(s);
            const size_t bytes = n * sizeof(float);
            if (n > red_.cap && cap.active)
                throw std::runtime_error("tp: all-reduce larger than any before it inside a graph capture");
            flush_group();
            if (n > red_.cap) {  // grows outside graph capture only: the first call of a size is an eager one
                RedBuf next;
                void * a = nullptr;
                cck(cudaHostAlloc(&a, bytes, cudaHostAllocPortable), "pinned all-reduce");
                next.own = static_cast<float *>(a);
                next.cap = n;
                if (red_.own) {
                    if (red_.captured) retired_red_.reserve(retired_red_.size() + 1);
                    // Ensure any prior eager reduction (including on another stream) finished before reclaiming red_.
                    for (auto & lp : link) {
                        if (!lp) continue;
                        if (lp->out_ev_valid) cck(cudaEventSynchronize(lp->out_ev), "all-reduce resize sync");
                        if (lp->in_ev_valid) cck(cudaEventSynchronize(lp->in_ev), "all-reduce resize sync");
                    }
                    cck(cudaStreamSynchronize(s), "all-reduce resize");
                    if (red_.captured) retired_red_.push_back(std::move(red_));
                }
                red_ = std::move(next);
            }
            submitted = true;
            if (group_depth_ > 0) group_submitted_ = true;
            // Order collective socket writes/reads after any prior P2P traffic on every peer link (eager or captured).
            for (auto & lp : link) {
                if (lp) fence_link_both(*lp, s, cap);
            }
            cck(cudaMemcpyAsync(red_.own, x, bytes, cudaMemcpyDeviceToHost, s), "all-reduce copy");
            auto op = std::make_unique<Op>(); op->kind = Op::kReduce; op->bytes = bytes; op->own = red_.own;
            launch(std::move(op), s, cap.active);
            if (cap.active) red_.captured = true;
            cck(cudaMemcpyAsync(x, red_.own, bytes, cudaMemcpyHostToDevice, s), "all-reduce copy back");
            for (auto & lp : link) {
                if (!lp) continue;
                record_staging_out(*lp, true, s, cap);
                record_staging_out(*lp, false, s, cap);
            }
        } catch (...) {
            reset_group_state(/*mark_dead=*/group_submitted_ || submitted);
            throw;
        }
    }

    bool alive() const noexcept override { return !aborted; }
    void shutdown() noexcept override { abort_transport(); }
    void group_begin() override { ++group_depth_; }
    void group_end() override {
        if (group_depth_ <= 0) throw std::logic_error("tp: group_end without group_begin");
        if (--group_depth_ == 0) {
            flush_group();
            group_submitted_ = false;
        }
    }
    void mark_clean_stop() noexcept override { clean_stop_.store(true); }
    void ctl_send(const void * buf, size_t bytes) override {
        if (rank_ == 0) ctl->fan_out(buf, bytes);
        else ctl->send(0, buf, bytes);
    }
    void ctl_recv(void * buf, size_t bytes) override {
        if (rank_ == 0 && world_ != 2) throw std::logic_error("tp: with more than two ranks rank 0 gathers (ctl_all_gather)");
        ctl->recv(rank_ == 0 ? 1 : 0, buf, bytes);
    }
    void ctl_all_gather(const void * mine, void * all, size_t bytes) override { ctl->all_gather(mine, all, bytes); }
    int local_ranks() const override { return ctl->local_ranks(); }
    int local_downstream() const override { return ctl->local_downstream(); }

private:
    int rank_ = 0, world_ = 1;
    std::unique_ptr<CtlStar> ctl;
    std::vector<std::unique_ptr<Link>> link;  // by rank (null: self)
    int uncaught_at_ctor_ = std::uncaught_exceptions();
    std::atomic<bool> stop{false}, aborted{false}, clean_stop_{false};
    std::atomic<int> active_cbs_{0};
    std::mutex teardown_m_;
    std::condition_variable cb_cv_;
    bool torn_down_ = false;
    std::thread watchdog;
    std::mutex ops_m;
    std::list<std::unique_ptr<Op>> kept;  // ops captured into graphs
    RedBuf red_;
    std::vector<RedBuf> retired_red_;  // prior reduction buffers retained only when captured by a reduction graph
    int group_depth_ = 0;
    bool group_submitted_ = false;
    bool group_has_ops_ = false;
    std::vector<PeerQueue> group_send_;
    std::vector<PeerQueue> group_recv_;
    std::vector<BatchSlice> batch_buf_;
};

std::vector<Model::RankDevice> gather_tp_ranks(CtlStar & ctl) {
    struct Wire {
        char host[256];
        char bus[32];
        char name[256];
        uint64_t total_bytes;
    };
    static_assert(sizeof(Wire) == 552 && std::is_trivially_copyable_v<Wire>, "Wire layout must be fixed POD");
    auto copy_str = [](char * dst, size_t cap, const std::string & src) {
        if (cap > 1 && !src.empty()) std::memcpy(dst, src.data(), std::min(src.size(), cap - 1));
    };
    auto read_str = [](const char * src, size_t cap) {
        return std::string(src, size_t(std::find(src, src + cap, '\0') - src));
    };
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    const Model::RankDevice local = TpComm::probe_local_rank(0, dev);
    Wire mine{};
    copy_str(mine.host, sizeof mine.host, local.host);
    copy_str(mine.bus, sizeof mine.bus, local.bus);
    copy_str(mine.name, sizeof mine.name, local.name);
    mine.total_bytes = local.total_bytes;
    const int world = ctl.world();
    std::vector<Wire> all(static_cast<size_t>(world));
    ctl.all_gather(&mine, all.data(), sizeof mine);
    std::vector<Model::RankDevice> out;
    out.reserve(static_cast<size_t>(world));
    for (int r = 0; r < world; ++r) {
        const auto & w = all[size_t(r)];
        Model::RankDevice d;
        d.rank = r;
        d.host = read_str(w.host, sizeof w.host);
        d.bus = read_str(w.bus, sizeof w.bus);
        d.name = read_str(w.name, sizeof w.name);
        d.total_bytes = w.total_bytes;
        out.push_back(std::move(d));
    }
    return out;
}
}  // namespace

TpComm::TpComm(int rank, int world, const std::string & peer, int port, const std::string & protocol)
    : rank_(rank), world_(world) {
    if (world < 2 || world > kMaxRanks || rank < 0 || rank >= world)
        throw std::invalid_argument("tp: rank " + std::to_string(rank) + " of " + std::to_string(world) +
                                    " (2 .. " + std::to_string(kMaxRanks) + " ranks)");
    std::vector<char> blob;
    std::string tag = std::string(TQLLM_COMMIT) + "/tp3";
    if (!protocol.empty()) tag += "/" + protocol;
    auto ctl = std::make_unique<CtlStar>(rank, world, peer, port, blob, tag);
    ranks_ = gather_tp_ranks(*ctl);
    const int32_t my_nccl = nccl_transport_version();
    std::vector<int32_t> all_nccl(static_cast<size_t>(world), 0);
    ctl->all_gather(&my_nccl, all_nccl.data(), sizeof my_nccl);
    if (choose_tp_transport(all_nccl) == TpTransportChoice::Nccl) {
        tr_ = make_nccl_transport(rank, world, std::move(ctl));
        return;
    }
    const bool any_nccl = std::any_of(all_nccl.begin(), all_nccl.end(), [](int32_t v) { return v > 0; });
    if (rank == 0 && any_nccl) {
        std::string v;
        for (int32_t n : all_nccl) v += (v.empty() ? "" : ", ") + (n > 0 ? std::to_string(n) : std::string("none"));
        std::fprintf(stderr, "tp: using host-TCP transport, slower than NCCL (NCCL version per rank: %s)\n", v.c_str());
    }
    tr_ = std::make_unique<HostTransport>(rank, world, peer, std::move(ctl));
}
}  // namespace tqllm
