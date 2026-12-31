#include "tp_comm_internal.hpp"
#include "tp_comm_rules.hpp"
#include "ctl_star.hpp"
#include "platform/sock.hpp"

// Multi-process TpComm entry point and host-TCP transport: ranks negotiate over CtlStar and use NCCL when all ranks share
// one NCCL version, else pass device data through pinned host memory over TCP.
// Each op stays ordered on its CUDA stream and can be captured in a graph: a send copies device -> pinned staging, then a
// host callback writes the bytes to the peer's data link; a recv's host callback takes the next bytes the link delivered
// into staging, then a copy moves them to the device. A reader thread per link drains the socket into a queue, so a
// rank's writes never wait for the other rank to post its recv. Balanced group_begin() / group_end() calls coalesce
// adjacent same-direction, same-peer, same-stream transfers (up to kStage) into one host callback and socket write/read.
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
    std::deque<Chunk> q;  // received blocks, not yet taken (the first one from offset `head`)
    std::vector<std::unique_ptr<char[]>> free_chunks;  // recycled read buffers (no zero-init / munmap on hot path)
    size_t head = 0;
    bool closed = false;
    std::thread reader;
    std::function<void()> on_fatal;

    Link() = default;
    Link(const Link &) = delete;
    Link & operator=(const Link &) = delete;

    void shutdown_fd() noexcept {
        if (fd != sock::kBad) sock::shutdown(fd);
    }

    void stop_reader() noexcept {
        shutdown_fd();
        {
            std::lock_guard<std::mutex> g(m);
            closed = true;
        }
        cv.notify_all();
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
                for (;;) {
                    std::unique_ptr<char[]> buf;
                    {
                        std::lock_guard<std::mutex> g(m);
                        if (!free_chunks.empty()) {
                            buf = std::move(free_chunks.back());
                            free_chunks.pop_back();
                        }
                    }
                    if (!buf) buf.reset(new char[kRecvChunk]);
                    const std::ptrdiff_t k = sock::recv_some(fd, buf.get(), kRecvChunk);
                    std::lock_guard<std::mutex> g(m);
                    if (k <= 0) { closed = true; cv.notify_all(); return; }
                    q.push_back(Chunk{std::move(buf), size_t(k)});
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
        std::unique_lock<std::mutex> g(m);
        while (n) {
            cv.wait(g, [&] { return !q.empty() || closed; });
            if (q.empty()) return false;
            Chunk & b = q.front();
            const size_t k = std::min(n, b.len - head);
            std::memcpy(dst, b.data.get() + head, k);
            head += k; dst += k; n -= k;
            if (head == b.len) {
                if (free_chunks.size() < kMaxFreeChunks) free_chunks.push_back(std::move(b.data));
                q.pop_front();
                head = 0;
            }
        }
        return true;
    }
};

// what a host callback does; kept alive as long as a captured graph may replay it
struct Op {
    enum Kind { kSend, kRecv, kReduce } kind;
    Link * link = nullptr;
    size_t bytes = 0;
    std::atomic<bool> * dead = nullptr;
    // kReduce: every link, the rank's own values in `own` (pinned), the sum written back there
    std::vector<Link *> links;
    float * own = nullptr;
    float * tmp = nullptr;
    int rank = 0;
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
        float * tmp = nullptr;
        size_t cap = 0;
        bool captured = false;

        RedBuf() = default;
        RedBuf(const RedBuf &) = delete;
        RedBuf & operator=(const RedBuf &) = delete;
        RedBuf(RedBuf && o) noexcept : own(o.own), tmp(o.tmp), cap(o.cap), captured(o.captured) {
            o.own = nullptr; o.tmp = nullptr; o.cap = 0; o.captured = false;
        }
        RedBuf & operator=(RedBuf && o) noexcept {
            if (this != &o) {
                reset();
                own = o.own; tmp = o.tmp; cap = o.cap; captured = o.captured;
                o.own = nullptr; o.tmp = nullptr; o.cap = 0; o.captured = false;
            }
            return *this;
        }
        void reset() noexcept {
            if (own) { (void)cudaFreeHost(own); own = nullptr; }
            if (tmp) { (void)cudaFreeHost(tmp); tmp = nullptr; }
            cap = 0;
            captured = false;
        }
        ~RedBuf() { reset(); }
    };

    static constexpr int kCleanBarrierTimeoutMs = 5000;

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
        link.clear();
        red_.reset();
        retired_red_.clear();
    }

    void stop_threads(bool abort_peers = false) noexcept {
        stop = true;
        if (abort_peers) {
            aborted = true;
            if (ctl) ctl->shutdown_all();
        }
        if (watchdog.joinable()) watchdog.join();
        for (auto & l : link) if (l) l->stop_reader();
    }

    void abort_transport() noexcept {
        aborted = true;
        if (ctl) ctl->shutdown_all();
        for (auto & l : link) {
            if (!l) continue;
            l->shutdown_fd();
            {
                std::lock_guard<std::mutex> g(l->m);
                l->closed = true;
            }
            l->cv.notify_all();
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
        try {
            if (op->dead && *op->dead) throw std::runtime_error("dead");
            if (op->kind == Op::kSend) {
                write_all(op->link->fd, op->link->out, op->bytes);
            } else if (op->kind == Op::kRecv) {
                if (!op->link->take(op->link->in, op->bytes)) throw std::runtime_error("closed");
            } else {
                const size_t n = op->bytes / sizeof(float);
                for (Link * l : op->links) if (l) write_all(l->fd, op->own, op->bytes);
                // sum in rank order on every rank, so every rank gets the same bits
                std::memset(op->tmp, 0, op->bytes);
                for (int r = 0; r < int(op->links.size()); ++r) {
                    const float * src = op->own;
                    std::vector<float> got;
                    if (r != op->rank) {
                        got.resize(n);
                        if (!op->links[size_t(r)]->take(reinterpret_cast<char *>(got.data()), op->bytes)) throw std::runtime_error("closed");
                        src = got.data();
                    }
                    for (size_t i = 0; i < n; ++i) op->tmp[i] += src[i];
                }
                std::memcpy(op->own, op->tmp, op->bytes);
            }
        } catch (const std::exception & e) {
            std::fprintf(stderr, "tp: host link %s failed: %s\n",
                         op->kind == Op::kSend ? "send" : op->kind == Op::kRecv ? "recv" : "all-reduce", e.what());
            if (op->dead) *op->dead = true;
            if (op->kind == Op::kRecv && op->link) std::memset(op->link->in, 0, op->bytes);
        }
        if (op->once) delete op;
    }

    // queue op's host callback on s; a captured op is kept for the graph's lifetime
    void launch(std::unique_ptr<Op> op, cudaStream_t s, bool capturing) {
        op->dead = &aborted;
        Op * raw = op.get();
        if (capturing) {
            raw->once = false;
            std::lock_guard<std::mutex> g(ops_m);
            kept.push_back(std::move(op));
        } else {
            op.release();
        }
        cck(cudaLaunchHostFunc(s, &HostTransport::run, raw), "host callback");
    }

    struct PendingSlice {
        void * buf = nullptr;
        size_t bytes = 0;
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
        pending_.clear();
        pending_bytes_ = 0;
        group_submitted_ = false;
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
        bool & ev_valid = is_send ? l.out_ev_valid : l.in_ev_valid;
        if (ev_valid && last_s != s) {
            cck(cudaStreamWaitEvent(s, ev, 0), "staging event wait");
            ev_valid = false;
        }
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

    void flush_group() {
        if (pending_.empty()) return;
        flush_buf_.clear();
        flush_buf_.swap(pending_);
        const size_t total = pending_bytes_;
        const bool is_send = pending_send_;
        const int peer = pending_peer_;
        cudaStream_t s = pending_stream_;
        pending_bytes_ = 0;
        bool submitted = false;
        try {
            live();
            Link & l = to(peer);
            const CaptureState cap = capture_info(s);
            submitted = true;
            if (group_depth_ > 0) group_submitted_ = true;
            fence_staging_in(l, is_send, s, cap);
            if (is_send) {
                size_t off = 0;
                for (const auto & it : flush_buf_) {
                    cck(cudaMemcpyAsync(l.out + off, it.buf, it.bytes, cudaMemcpyDeviceToHost, s), "send copy");
                    off += it.bytes;
                }
                launch_link_op(Op::kSend, l, total, s, cap.active);
            } else {
                launch_link_op(Op::kRecv, l, total, s, cap.active);
                size_t off = 0;
                for (const auto & it : flush_buf_) {
                    cck(cudaMemcpyAsync(it.buf, l.in + off, it.bytes, cudaMemcpyHostToDevice, s), "recv copy");
                    off += it.bytes;
                }
            }
            record_staging_out(l, is_send, s, cap);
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
            if (group_depth_ > 0 && bytes <= kStage) {
                const bool compat = !pending_.empty() && pending_send_ == is_send && pending_peer_ == peer &&
                                    pending_stream_ == s && pending_bytes_ + bytes <= kStage;
                if (!pending_.empty() && !compat) flush_group();
                if (pending_.empty()) {
                    pending_send_ = is_send;
                    pending_peer_ = peer;
                    pending_stream_ = s;
                }
                pending_.push_back({buf, bytes});
                pending_bytes_ += bytes;
                return;
            }
            flush_group();
            const CaptureState cap = capture_info(s);
            submitted = true;
            if (group_depth_ > 0) group_submitted_ = true;
            fence_staging_in(l, is_send, s, cap);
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
            flush_group();
            auto * out = static_cast<char *>(recvp);
            cck(cudaMemcpyAsync(out + size_t(rank_) * bytes, sendp, bytes, cudaMemcpyDeviceToDevice, s), "all-gather own");
            for (int r = 0; r < world_; ++r) if (r != rank_) send(sendp, bytes, r, s);
            for (int r = 0; r < world_; ++r) if (r != rank_) recv(out + size_t(r) * bytes, bytes, r, s);
        } catch (...) {
            reset_group_state(/*mark_dead=*/group_submitted_);
            throw;
        }
    }

    void all_reduce_sum(float * x, size_t n, cudaStream_t s) override {
        bool submitted = false;
        try {
            live();
            const CaptureState cap = capture_info(s);
            const size_t bytes = n * sizeof(float);
            if (n > red_.cap && cap.active)
                throw std::runtime_error("tp: all-reduce larger than any before it inside a graph capture");
            flush_group();
            if (n > red_.cap) {  // grows outside graph capture only: the first call of a size is an eager one
                RedBuf next;
                void * a = nullptr; void * b = nullptr;
                cck(cudaHostAlloc(&a, bytes, cudaHostAllocPortable), "pinned all-reduce");
                next.own = static_cast<float *>(a);
                cck(cudaHostAlloc(&b, bytes, cudaHostAllocPortable), "pinned all-reduce");
                next.tmp = static_cast<float *>(b);
                next.cap = n;
                if (red_.captured) retired_red_.reserve(retired_red_.size() + 1);
                // Ensure any prior eager reduction (including on another stream) finished before reclaiming red_.
                for (auto & lp : link) {
                    if (!lp) continue;
                    if (lp->out_ev_valid) cck(cudaEventSynchronize(lp->out_ev), "all-reduce resize sync");
                    if (lp->in_ev_valid) cck(cudaEventSynchronize(lp->in_ev), "all-reduce resize sync");
                }
                cck(cudaStreamSynchronize(s), "all-reduce resize");
                if (red_.captured) retired_red_.push_back(std::move(red_));
                red_ = std::move(next);
            }
            submitted = true;
            if (group_depth_ > 0) group_submitted_ = true;
            // Order collective socket writes/reads after any prior P2P traffic on every peer link (eager or captured).
            for (auto & lp : link) {
                if (!lp) continue;
                fence_staging_in(*lp, true, s, cap);
                fence_staging_in(*lp, false, s, cap);
            }
            cck(cudaMemcpyAsync(red_.own, x, bytes, cudaMemcpyDeviceToHost, s), "all-reduce copy");
            auto op = std::make_unique<Op>(); op->kind = Op::kReduce; op->bytes = bytes; op->own = red_.own; op->tmp = red_.tmp; op->rank = rank_;
            for (int r = 0; r < world_; ++r) op->links.push_back(r == rank_ ? nullptr : &to(r));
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
    std::thread watchdog;
    std::mutex ops_m;
    std::list<std::unique_ptr<Op>> kept;  // ops captured into graphs
    RedBuf red_;
    std::vector<RedBuf> retired_red_;  // prior reduction buffer pairs retained only when captured by a reduction graph
    int group_depth_ = 0;
    bool group_submitted_ = false;
    bool pending_send_ = false;
    int pending_peer_ = -1;
    cudaStream_t pending_stream_ = nullptr;
    std::vector<PendingSlice> pending_;
    std::vector<PendingSlice> flush_buf_;
    size_t pending_bytes_ = 0;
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
