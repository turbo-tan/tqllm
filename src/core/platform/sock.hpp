#pragma once
// Minimal TCP socket layer for the multi-GPU control and data links: POSIX sockets, or Winsock on Windows.
#include "std_fds.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX  // windows.h min / max macros break std::min
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace tqllm::sock {
using fd_t = std::intptr_t;  // a SOCKET handle fits (Windows), an int fd too
constexpr fd_t kBad = -1;
#ifdef _WIN32
inline SOCKET native(fd_t fd) { return SOCKET(fd); }
#else
inline int native(fd_t fd) { return int(fd); }
#endif

inline void init() {
#ifdef _WIN32
    static const bool ok = [] { WSADATA d; return WSAStartup(MAKEWORD(2, 2), &d) == 0; }();
    (void)ok;
#endif
}
inline fd_t tcp() {
    init();
#ifdef _WIN32
    const SOCKET s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    return s == INVALID_SOCKET ? kBad : fd_t(s);
#else
    return fd_t(tqllm::off_std_fds(::socket(AF_INET, SOCK_STREAM, 0)));
#endif
}
inline void close(fd_t fd) {
    if (fd == kBad) return;
#ifdef _WIN32
    ::closesocket(SOCKET(fd));
#else
    ::close(int(fd));
#endif
}
inline void shutdown(fd_t fd) {
#ifdef _WIN32
    ::shutdown(SOCKET(fd), SD_BOTH);
#else
    ::shutdown(int(fd), SHUT_RDWR);
#endif
}
// bytes moved (> 0), or <= 0 when the connection is gone
inline std::ptrdiff_t send_some(fd_t fd, const void * p, size_t n) {
#ifdef _WIN32
    return ::send(SOCKET(fd), static_cast<const char *>(p), int(n > (1u << 30) ? (1u << 30) : n), 0);
#else
    return ::send(int(fd), p, n, MSG_NOSIGNAL);
#endif
}
inline std::ptrdiff_t recv_some(fd_t fd, void * p, size_t n) {
#ifdef _WIN32
    return ::recv(SOCKET(fd), static_cast<char *>(p), int(n > (1u << 30) ? (1u << 30) : n), 0);
#else
    return ::recv(int(fd), p, n, 0);
#endif
}
inline void nodelay(fd_t fd) {
    int one = 1;
    setsockopt(native(fd), IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char *>(&one), sizeof one);
}
inline void reuse(fd_t fd) {
    int one = 1;
    setsockopt(native(fd), SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char *>(&one), sizeof one);
}
inline bool bind_listen(fd_t fd, int port, int backlog) {
    sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(uint16_t(port)); a.sin_addr.s_addr = htonl(INADDR_ANY);
    return ::bind(native(fd), reinterpret_cast<sockaddr *>(&a), sizeof a) == 0 &&
           ::listen(native(fd), backlog) == 0;
}
inline int local_port(fd_t fd) {
    sockaddr_in a{}; socklen_t len = sizeof a;
    if (::getsockname(native(fd), reinterpret_cast<sockaddr *>(&a), &len)) return -1;
    return ntohs(a.sin_port);
}
inline std::string peer_ip(fd_t fd) {
    sockaddr_in a{}; socklen_t len = sizeof a;
    if (::getpeername(native(fd), reinterpret_cast<sockaddr *>(&a), &len)) return "";
    char b[INET_ADDRSTRLEN] = {};
    return inet_ntop(AF_INET, &a.sin_addr, b, sizeof b) ? std::string(b) : std::string();
}
inline fd_t accept(fd_t ls) {
#ifdef _WIN32
    const SOCKET s = ::accept(SOCKET(ls), nullptr, nullptr);
    return s == INVALID_SOCKET ? kBad : fd_t(s);
#else
    return fd_t(tqllm::off_std_fds(::accept(int(ls), nullptr, nullptr)));
#endif
}
inline bool connect(fd_t fd, const std::string & ip, int port) {
    sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(uint16_t(port));
    if (inet_pton(AF_INET, ip.c_str(), &a.sin_addr) != 1) return false;
    return ::connect(native(fd), reinterpret_cast<sockaddr *>(&a), sizeof a) == 0;
}
inline bool valid_ip(const std::string & ip) { in_addr x{}; return inet_pton(AF_INET, ip.c_str(), &x) == 1; }
// wait up to ms for fd to become readable: 1 = readable, 0 = timeout/EINTR, -1 = error or hangup
inline int wait_readable(fd_t fd, int ms) {
#ifdef _WIN32
    WSAPOLLFD p{};
    p.fd = SOCKET(fd);
    p.events = POLLIN;
    const int r = WSAPoll(&p, 1, ms);
#else
    pollfd p{int(fd), POLLIN, 0};
    const int r = ::poll(&p, 1, ms);
    if (r < 0 && errno == EINTR) return 0;
#endif
    if (r == 0) return 0;
    if (r < 0) return -1;
    if (p.revents & (POLLERR | POLLNVAL)) return -1;
    if (p.revents & POLLIN) return 1;  // check POLLIN before POLLHUP so a final byte is still read
    return -1;
}
// wait up to ms across n fds; states[i]: 1 = readable, 0 = idle, -1 = error or hangup. Returns poll result (0 on EINTR).
inline int poll_readable(const fd_t * fds, size_t n, int ms, int * states) {
    if (n == 0) return 0;
    for (size_t i = 0; i < n; ++i) states[i] = 0;
#ifdef _WIN32
    std::vector<WSAPOLLFD> p(n);
    for (size_t i = 0; i < n; ++i) {
        p[i].fd = SOCKET(fds[i]);
        p[i].events = POLLIN;
        p[i].revents = 0;
    }
    const int r = WSAPoll(p.data(), ULONG(n), ms);
#else
    std::vector<pollfd> p(n);
    for (size_t i = 0; i < n; ++i) p[i] = {int(fds[i]), POLLIN, 0};
    const int r = ::poll(p.data(), n, ms);
    if (r < 0 && errno == EINTR) return 0;
#endif
    if (r <= 0) return r;
    for (size_t i = 0; i < n; ++i) {
        if (p[i].revents & (POLLERR | POLLNVAL)) states[i] = -1;
        else if (p[i].revents & POLLIN) states[i] = 1;  // check POLLIN before POLLHUP so a final byte is still read
        else if (p[i].revents & POLLHUP) states[i] = -1;
    }
    return r;
}
// true once the peer hung up or the link failed (waits up to ms)
inline bool hung_up(const fd_t * fds, size_t n, int ms) {
#ifdef _WIN32
    WSAPOLLFD p[16] = {};
    for (size_t i = 0; i < n && i < 16; ++i) { p[i].fd = SOCKET(fds[i]); p[i].events = 0; }
    if (WSAPoll(p, ULONG(n < 16 ? n : 16), ms) <= 0) return false;
    for (size_t i = 0; i < n && i < 16; ++i) if (p[i].revents & (POLLHUP | POLLERR | POLLNVAL)) return true;
    return false;
#else
#ifdef POLLRDHUP  // Linux: the peer's close shows without reading
    constexpr short kHup = POLLRDHUP;
#else  // macOS / BSD: a readable socket whose peek reads 0 bytes is closed
    constexpr short kHup = POLLIN;
#endif
    pollfd p[16] = {};
    for (size_t i = 0; i < n && i < 16; ++i) p[i] = {int(fds[i]), kHup, 0};
    if (::poll(p, n < 16 ? n : 16, ms) <= 0) return false;
    for (size_t i = 0; i < n && i < 16; ++i) {
        if (p[i].revents & (POLLHUP | POLLERR | POLLNVAL)) return true;
#ifdef POLLRDHUP
        if (p[i].revents & POLLRDHUP) return true;
#else
        char c;
        if ((p[i].revents & POLLIN) && ::recv(int(fds[i]), &c, 1, MSG_PEEK | MSG_DONTWAIT) == 0) return true;
#endif
    }
    return false;
#endif
}
inline std::string hostname() {
    init();
    char h[256] = {};
    gethostname(h, sizeof h - 1);
    return h;
}
}  // namespace tqllm::sock
