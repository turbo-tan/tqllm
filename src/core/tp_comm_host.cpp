#include "tp_comm_internal.hpp"
#include "tp_comm_rules.hpp"
#include "ctl_star.hpp"
#include "platform/sock.hpp"

// Multi-process TpComm entry point and host-TCP transport: ranks negotiate over CtlStar and use NCCL when all ranks share
// one NCCL version, else pass device data through pinned host memory over TCP.
// Each op stays ordered on its CUDA stream and can be captured in a graph: a send copies device -> pinned staging, then a
// host callback writes the bytes to the peer's data link; a recv's host callback takes the next bytes the link delivered
// into staging, then a copy moves them to the device. A reader thread per link drains the socket into a queue, so a
// rank's writes never wait for the other rank to post its recv (group_begin / group_end need no pairing).
// Layer split moves one hidden state per step (a few KB per column); a prefill chunk tens of MB.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <list>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#ifndef TQLLM_COMMIT
#define TQLLM_COMMIT "dev"
#endif

namespace tqllm {
namespace {
constexpr size_t kStage = size_t(64) << 20;  // pinned staging per link and direction; larger messages go in pieces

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
    sock::fd_t fd = sock::kBad;
    char * out = nullptr;  // pinned staging, device -> host -> socket
    char * in = nullptr;   // pinned staging, socket -> host -> device
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::vector<char>> q;  // received blocks, not yet taken (the first one from offset `head`)
    size_t head = 0;
    bool closed = false;
    std::thread reader;
    std::atomic<bool> * dead = nullptr;

    void start() {
        reader = std::thread([this] {
            for (;;) {
                std::vector<char> buf(size_t(4) << 20);
                const std::ptrdiff_t k = sock::recv_some(fd, buf.data(), buf.size());
                std::lock_guard<std::mutex> g(m);
                if (k <= 0) { closed = true; cv.notify_all(); return; }
                buf.resize(size_t(k));
                q.push_back(std::move(buf));
                cv.notify_all();
            }
        });
    }
    // the next n received bytes into dst; false if the peer went away first
    bool take(char * dst, size_t n) {
        std::unique_lock<std::mutex> g(m);
        while (n) {
            cv.wait(g, [&] { return !q.empty() || closed; });
            if (q.empty()) return false;
            const std::vector<char> & b = q.front();
            const size_t k = std::min(n, b.size() - head);
            std::memcpy(dst, b.data() + head, k);
            head += k; dst += k; n -= k;
            if (head == b.size()) { q.pop_front(); head = 0; }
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
                cck(cudaHostAlloc(&b, kStage, cudaHostAllocPortable), "pinned staging");
                l->out = static_cast<char *>(a); l->in = static_cast<char *>(b);
                l->dead = &aborted;
                l->start();
            }
        watchdog = std::thread([this] {
            const std::vector<std::intptr_t> fds = ctl->fds();
            for (;;) {
                if (sock::hung_up(fds.data(), fds.size(), 100)) {
                    if (stop.load() && clean_stop_.load()) return;
                    std::fprintf(stderr, "tp: a rank went away\n");
                    aborted = true;
                    ctl->shutdown_all();
                    for (auto & l : link) if (l) sock::shutdown(l->fd);
                    return;
                }
                if (stop.load()) return;
            }
        });
    }

    ~HostTransport() override {
        const TpTeardownAction action = choose_nccl_teardown(
            aborted.load(), clean_stop_.load(), std::uncaught_exceptions(), uncaught_at_ctor_);
        stop = true;
        if (action == TpTeardownAction::Abort) {
            aborted = true;
            ctl->shutdown_all();
        }
        if (watchdog.joinable()) watchdog.join();
        for (auto & l : link)
            if (l) {
                sock::shutdown(l->fd);
                if (l->reader.joinable()) l->reader.join();
                sock::close(l->fd);
                if (l->out) cudaFreeHost(l->out);
                if (l->in) cudaFreeHost(l->in);
            }
        if (red_own) cudaFreeHost(red_own);
        if (red_tmp) cudaFreeHost(red_tmp);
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
    void launch(std::unique_ptr<Op> op, cudaStream_t s) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        cck(cudaStreamIsCapturing(s, &cs), "capture status");
        op->dead = &aborted;
        Op * raw = op.get();
        if (cs != cudaStreamCaptureStatusNone) {
            raw->once = false;
            std::lock_guard<std::mutex> g(ops_m);
            kept.push_back(std::move(op));
        } else {
            op.release();
        }
        cck(cudaLaunchHostFunc(s, &HostTransport::run, raw), "host callback");
    }

    void send(const void * buf, size_t bytes, int peer, cudaStream_t s) override {
        live();
        Link & l = to(peer);
        for (size_t off = 0; off < bytes; off += kStage) {  // stream order keeps the staging free between pieces
            const size_t n = std::min(kStage, bytes - off);
            cck(cudaMemcpyAsync(l.out, static_cast<const char *>(buf) + off, n, cudaMemcpyDeviceToHost, s), "send copy");
            auto op = std::make_unique<Op>(); op->kind = Op::kSend; op->link = &l; op->bytes = n;
            launch(std::move(op), s);
        }
    }

    void recv(void * buf, size_t bytes, int peer, cudaStream_t s) override {
        live();
        Link & l = to(peer);
        for (size_t off = 0; off < bytes; off += kStage) {
            const size_t n = std::min(kStage, bytes - off);
            auto op = std::make_unique<Op>(); op->kind = Op::kRecv; op->link = &l; op->bytes = n;
            launch(std::move(op), s);
            cck(cudaMemcpyAsync(static_cast<char *>(buf) + off, l.in, n, cudaMemcpyHostToDevice, s), "recv copy");
        }
    }

    void broadcast(void * buf, size_t bytes, int root, cudaStream_t s) override {
        if (rank_ == root) { for (int r = 0; r < world_; ++r) if (r != root) send(buf, bytes, r, s); }
        else recv(buf, bytes, root, s);
    }

    void all_gather(const void * sendp, void * recvp, size_t bytes, cudaStream_t s) override {
        auto * out = static_cast<char *>(recvp);
        cck(cudaMemcpyAsync(out + size_t(rank_) * bytes, sendp, bytes, cudaMemcpyDeviceToDevice, s), "all-gather own");
        for (int r = 0; r < world_; ++r) if (r != rank_) send(sendp, bytes, r, s);
        for (int r = 0; r < world_; ++r) if (r != rank_) recv(out + size_t(r) * bytes, bytes, r, s);
    }

    void all_reduce_sum(float * x, size_t n, cudaStream_t s) override {
        live();
        const size_t bytes = n * sizeof(float);
        if (n > red_n) {  // grows outside graph capture only: the first call of a size is an eager one
            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
            cck(cudaStreamIsCapturing(s, &cs), "capture status");
            if (cs != cudaStreamCaptureStatusNone) throw std::runtime_error("tp: all-reduce larger than any before it inside a graph capture");
            cck(cudaStreamSynchronize(s), "all-reduce resize");
            if (red_own) cudaFreeHost(red_own);
            if (red_tmp) cudaFreeHost(red_tmp);
            void * a = nullptr; void * b = nullptr;
            cck(cudaHostAlloc(&a, bytes, cudaHostAllocPortable), "pinned all-reduce");
            cck(cudaHostAlloc(&b, bytes, cudaHostAllocPortable), "pinned all-reduce");
            red_own = static_cast<float *>(a); red_tmp = static_cast<float *>(b); red_n = n;
        }
        cck(cudaMemcpyAsync(red_own, x, bytes, cudaMemcpyDeviceToHost, s), "all-reduce copy");
        auto op = std::make_unique<Op>(); op->kind = Op::kReduce; op->bytes = bytes; op->own = red_own; op->tmp = red_tmp; op->rank = rank_;
        for (int r = 0; r < world_; ++r) op->links.push_back(r == rank_ ? nullptr : &to(r));
        launch(std::move(op), s);
        cck(cudaMemcpyAsync(x, red_own, bytes, cudaMemcpyHostToDevice, s), "all-reduce copy back");
    }

    bool alive() const noexcept override { return !aborted; }
    void shutdown() noexcept override {
        aborted = true;
        ctl->shutdown_all();
    }
    void mark_clean_stop() noexcept override { clean_stop_.store(true); }
    void group_begin() override {}
    void group_end() override {}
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
    float * red_own = nullptr;
    float * red_tmp = nullptr;
    size_t red_n = 0;
};
}  // namespace

TpComm::TpComm(int rank, int world, const std::string & peer, int port, const std::string & protocol)
    : rank_(rank), world_(world) {
    if (world < 2 || world > kMaxRanks || rank < 0 || rank >= world)
        throw std::invalid_argument("tp: rank " + std::to_string(rank) + " of " + std::to_string(world) +
                                    " (2 .. " + std::to_string(kMaxRanks) + " ranks)");
    std::vector<char> blob;
    std::string tag = std::string(TQLLM_COMMIT) + "/tp";
    if (!protocol.empty()) tag += "/" + protocol;
    auto ctl = std::make_unique<CtlStar>(rank, world, peer, port, blob, tag);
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
