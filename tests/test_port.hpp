#pragma once
// A port for the ranks of one test. A number from the process id alone can be taken by another program: then rank 0 stops with
// "tp: cannot listen on port N".
#include "os_file.hpp"
#include "platform/sock.hpp"

#include <atomic>
#include <cstdio>
#include <stdexcept>

namespace tqllm {
// The first port from `from` on that takes a listener, below 32768: Linux gives higher ports to outgoing connections.
inline int test_port_from(int from) {
    constexpr int lo = 20000, hi = 32768;
    for (int i = 0; i < hi - lo; ++i) {
        const int port = lo + (from - lo + i) % (hi - lo);
        const sock::fd_t fd = sock::tcp();
        if (fd == sock::kBad) throw std::runtime_error("test port: no socket");
        // without SO_REUSEADDR: with it Windows takes a port that another program listens on, and Linux one whose old connections linger
#ifdef _WIN32
        const BOOL excl = TRUE;
        setsockopt(sock::native(fd), SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char *>(&excl), sizeof excl);
#endif
        const bool ok = sock::bind_listen(fd, port, 1);
        sock::close(fd);
        if (ok) return port;
        std::fprintf(stderr, "test port: %d is in use, trying the next one\n", port);
    }
    throw std::runtime_error("test port: none free");
}
// Another port for each call in one process.
inline int test_port() {
    static std::atomic<int> next{20000 + int(os::process_id() % 12768)};
    const int port = test_port_from(next);
    next = port + 1;
    return port;
}
}  // namespace tqllm
