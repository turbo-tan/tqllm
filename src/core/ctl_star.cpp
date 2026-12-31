#include "ctl_star.hpp"

#include "platform/sock.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace tqllm {
namespace {
constexpr uint32_t kMagic = 0x74716c32;  // "tql2"
struct Hello { uint32_t magic; int32_t rank, world; char host[64]; char tag[64]; };
struct Reply { int32_t ok, local; uint32_t blob; char err[188]; int32_t local_down; };
static_assert(sizeof(Reply) == 204 && offsetof(Reply, err) == 12,
              "Reply wire offsets must stay compatible with older builds");

void full_io(sock::fd_t fd, void * p, size_t n, bool send) {
    auto * c = static_cast<char *>(p);
    while (n) {
        const std::ptrdiff_t k = send ? sock::send_some(fd, c, n) : sock::recv_some(fd, c, n);
        if (k <= 0) throw std::runtime_error("tp: control socket closed");
        c += k; n -= size_t(k);
    }
}
void put(char (&dst)[64], const std::string & s) { std::memset(dst, 0, sizeof dst); std::strncpy(dst, s.c_str(), sizeof dst - 1); }
std::string str(const char * s, size_t n) { size_t k = 0; while (k < n && s[k]) ++k; return std::string(s, k); }
}  // namespace

CtlStar::CtlStar(int rank, int world, const std::string & peer, int port, std::vector<char> & blob, const std::string & tag,
                 const std::string & host_in)
    : rank_(rank), world_(world), fd_(size_t(world > 0 ? world : 1), -1) {
    if (world < 2 || rank < 0 || rank >= world) throw std::invalid_argument("tp: rank " + std::to_string(rank) + " of " + std::to_string(world));
    if (tag.size() >= sizeof(Hello::tag))
        throw std::invalid_argument("tp: control handshake tag exceeds " + std::to_string(sizeof(Hello::tag) - 1) + " bytes");
    std::string host = host_in;
    if (host.empty()) host = sock::hostname();
    if (rank == 0) {
        const sock::fd_t ls = sock::tcp();
        sock::reuse(ls);
        if (!sock::bind_listen(ls, port, world)) {
            sock::close(ls);
            throw std::runtime_error("tp: cannot listen on port " + std::to_string(port));
        }
        std::vector<Hello> hello(static_cast<size_t>(world));
        std::vector<sock::fd_t> pending;  // connections in arrival order
        std::string err;
        for (int got = 1; got < world; ++got) {
            const sock::fd_t fd = sock::accept(ls);
            if (fd == sock::kBad) { sock::close(ls); throw std::runtime_error("tp: accept failed"); }
            sock::nodelay(fd);
            pending.push_back(fd);
            Hello h{};
            try { full_io(fd, &h, sizeof h, false); } catch (...) { err = "a rank hung up during the handshake"; break; }
            const std::string who = "rank " + std::to_string(h.rank) + " (" + str(h.host, sizeof h.host) + ")";
            if (h.magic != kMagic) err = "a connection on port " + std::to_string(port) + " is not a tqllm rank";
            else if (h.world != world) err = who + " was started with " + std::to_string(h.world) + " ranks, rank 0 with " + std::to_string(world);
            else if (h.rank < 1 || h.rank >= world) err = who + ": rank out of range";
            else if (fd_[size_t(h.rank)] >= 0) err = "two processes claim rank " + std::to_string(h.rank);
            else if (str(h.tag, sizeof h.tag) != tag) err = who + " runs build " + str(h.tag, sizeof h.tag) + ", rank 0 runs " + tag;
            if (!err.empty()) break;
            fd_[size_t(h.rank)] = fd;
            hello[size_t(h.rank)] = h;
        }
        sock::close(ls);
        put(hello[0].host, host);
        for (sock::fd_t fd : pending) {
            int r = -1;
            for (int i = 1; i < world; ++i) if (fd_[size_t(i)] == fd) r = i;
            Reply rep{}; rep.ok = err.empty(); rep.blob = uint32_t(blob.size());
            std::strncpy(rep.err, err.c_str(), sizeof rep.err - 1);
            if (r > 0) {
                for (int i = 0; i < world; ++i) {
                    if (std::strcmp(hello[size_t(i)].host, hello[size_t(r)].host) == 0) {
                        ++rep.local;
                        if (i > r) ++rep.local_down;
                    }
                }
            }
            try { full_io(fd, &rep, sizeof rep, true); if (rep.ok) full_io(fd, blob.data(), blob.size(), true); } catch (...) {}
        }
        if (!err.empty()) {
            for (sock::fd_t fd : pending) sock::close(fd);
            fd_.assign(fd_.size(), sock::kBad);
            throw std::runtime_error("tp: " + err);
        }
        local_ = 0;
        local_down_ = 0;
        for (int i = 0; i < world; ++i) {
            if (std::strcmp(hello[size_t(i)].host, hello[0].host) == 0) {
                ++local_;
                if (i > 0) ++local_down_;
            }
        }
    } else {
        if (!sock::valid_ip(peer)) throw std::runtime_error("tp: bad peer address " + peer);
        sock::fd_t fd = sock::kBad;
        for (int tries = 0;; ++tries) {
            fd = sock::tcp();
            if (sock::connect(fd, peer, port)) break;
            sock::close(fd);
            if (tries > 6000) throw std::runtime_error("tp: cannot reach rank 0 at " + peer + ":" + std::to_string(port) + " in 10 minutes");
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        sock::nodelay(fd);
        fd_[0] = fd;
        Hello h{}; h.magic = kMagic; h.rank = rank; h.world = world; put(h.host, host); put(h.tag, tag);
        Reply rep{};
        try {
            full_io(fd, &h, sizeof h, true);
            full_io(fd, &rep, sizeof rep, false);
        } catch (...) { sock::close(fd); fd_[0] = sock::kBad; throw std::runtime_error("tp: rank 0 at " + peer + " closed the handshake"); }
        if (!rep.ok) { sock::close(fd); fd_[0] = sock::kBad; throw std::runtime_error("tp: rank 0 refused: " + str(rep.err, sizeof rep.err)); }
        blob.resize(rep.blob);
        full_io(fd, blob.data(), blob.size(), false);
        local_ = rep.local;
        local_down_ = rep.local_down;
    }
}
CtlStar::~CtlStar() { for (sock::fd_t fd : fd_) sock::close(fd); }
sock::fd_t CtlStar::fd_of(int peer) const {
    if (peer < 0 || peer >= world_ || peer == rank_ || (rank_ != 0 && peer != 0) || fd_[size_t(peer)] == sock::kBad)
        throw std::logic_error("tp: no control link from rank " + std::to_string(rank_) + " to rank " + std::to_string(peer));
    return fd_[size_t(peer)];
}
void CtlStar::send(int peer, const void * p, size_t n) { full_io(fd_of(peer), const_cast<void *>(p), n, true); }
void CtlStar::recv(int peer, void * p, size_t n) { full_io(fd_of(peer), p, n, false); }
void CtlStar::fan_out(const void * p, size_t n) {
    if (rank_ != 0) throw std::logic_error("tp: only rank 0 sends to every rank");
    for (int r = 1; r < world_; ++r) send(r, p, n);
}
void CtlStar::all_gather(const void * mine, void * all, size_t bytes) {
    auto * out = static_cast<char *>(all);
    if (rank_ == 0) {
        std::memcpy(out, mine, bytes);
        for (int r = 1; r < world_; ++r) recv(r, out + size_t(r) * bytes, bytes);
        fan_out(out, size_t(world_) * bytes);
    } else {
        send(0, mine, bytes);
        recv(0, out, size_t(world_) * bytes);
    }
}
bool CtlStar::wait_clean_barrier(uint8_t byte, int timeout_ms, const std::atomic<bool> * cancel) {
    if (world_ < 2) return false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms < 0 ? 0 : timeout_ms);
    auto slice_ms = [&] {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return 0;
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        if (rem <= 0) return 1;
        return rem > 50 ? 50 : int(rem);
    };
    uint8_t b = 0;
    if (rank_ == 0) {
        const size_t n_peers = size_t(world_ - 1);
        std::vector<sock::fd_t> pfds;
        pfds.reserve(n_peers);
        for (int r = 1; r < world_; ++r) {
            if (fd_[size_t(r)] == sock::kBad) return false;
            pfds.push_back(fd_[size_t(r)]);
        }
        std::vector<int> states(n_peers, 0);
        std::vector<uint8_t> got(n_peers, 0);
        size_t remaining = n_peers;
        while (remaining > 0) {
            if (cancel && cancel->load()) return false;
            const int wait_ms = slice_ms();
            if (wait_ms <= 0) return false;
            const int rc = sock::poll_readable(pfds.data(), pfds.size(), wait_ms, states.data());
            if (rc < 0) return false;
            if (rc == 0) continue;
            for (size_t i = 0; i < n_peers; ++i) {
                if (got[i]) {
                    if (states[i] != 0) return false;
                    continue;
                }
                if (states[i] < 0) return false;
                if (states[i] > 0) {
                    if (sock::recv_some(pfds[i], &b, 1) != 1 || b != byte) return false;
                    got[i] = 1;
                    --remaining;
                }
            }
        }
        // Reject if any peer already hung up (e.g. timed out after buffering its barrier byte).
        if (sock::hung_up(pfds.data(), pfds.size(), 0)) return false;
        for (int r = 1; r < world_; ++r) {
            if (fd_[size_t(r)] == sock::kBad || sock::send_some(fd_[size_t(r)], &byte, 1) != 1) return false;
        }
        return true;
    }
    if (fd_[0] == sock::kBad || sock::send_some(fd_[0], &byte, 1) != 1) return false;
    for (;;) {
        if (cancel && cancel->load()) return false;
        const int wait_ms = slice_ms();
        if (wait_ms <= 0) return false;
        const int r = sock::wait_readable(fd_[0], wait_ms);
        if (r == 0) continue;
        if (r < 0) return false;
        return sock::recv_some(fd_[0], &b, 1) == 1 && b == byte;
    }
}
std::vector<sock::fd_t> CtlStar::fds() const {
    std::vector<sock::fd_t> v;
    for (sock::fd_t fd : fd_) if (fd != sock::kBad) v.push_back(fd);
    return v;
}
void CtlStar::shutdown_all() { for (sock::fd_t fd : fd_) if (fd != sock::kBad) sock::shutdown(fd); }
std::string CtlStar::peer_ip(int r) const { return sock::peer_ip(fd_of(r)); }
}  // namespace tqllm
