// A stray close(0) in the process (a library's mistake) must not cut off a client or a model file. No model, no card.
#include "os_file.hpp"
#include "sock.hpp"
#include "std_fds.hpp"
#include "tools/serve/net.hpp"

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

static std::atomic<int> failed{0};
static void check(bool ok, const std::string & what) {
    if (!ok) { std::fprintf(stderr, "FAILED: %s\n", what.c_str()); ++failed; }
}

#ifndef _WIN32
#include <arpa/inet.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef __linux__
#include <sys/syscall.h>
// off_std_fds calls this one: the next `times` calls fail with `error`, as a signal or another thread can make them
static int dup2_error = 0, dup2_times = 0;
extern "C" int dup2(int from, int to) noexcept {
    if (dup2_times > 0) { --dup2_times; errno = dup2_error; return -1; }
    return from == to ? (::fcntl(from, F_GETFD) < 0 ? -1 : to) : int(::syscall(SYS_dup3, from, to, 0));
}
#endif

// 0 to 2 in use, without the code under test
static void fill_std() { int fd; while ((fd = ::open("/dev/null", O_RDWR)) >= 0 && fd <= 2) {} if (fd > 2) ::close(fd); }
static bool open_fd(int fd) { return ::fcntl(fd, F_GETFD) >= 0; }

// A server that answers `clients` one after the other, as tqserve does, while something closes file number 0 before every
// connection and once more between the request and its answer. Every client has to get the whole answer.
template <class Listen, class Accept>
static void serve_with_stray_closes(const char * name, Listen listen_on, Accept accept_one) {
    const std::string answer(1 << 20, 'x');
    const int ls = listen_on();
    sockaddr_in a{}; socklen_t n = sizeof a;
    if (ls < 0 || ::getsockname(ls, reinterpret_cast<sockaddr *>(&a), &n)) { check(false, std::string(name) + ": no listener"); return; }
    timeval wait{5, 0}; ::setsockopt(ls, SOL_SOCKET, SO_RCVTIMEO, &wait, sizeof wait);  // no wait without an end
    const int clients = 4;
    std::vector<int> cs;  // made before the first stray close of the server, and moved off 0 to 2 where the listener left one free
    for (int i = 0; i < clients; ++i) {
        int c = ::socket(AF_INET, SOCK_STREAM, 0);
        if (c <= 2) { const int up = ::fcntl(c, F_DUPFD, 3); ::close(c); c = up; }
        cs.push_back(c);
        ::setsockopt(cs.back(), SOL_SOCKET, SO_RCVTIMEO, &wait, sizeof wait);
    }
    std::thread server([&] {
        for (int i = 0; i < clients; ++i) {
            ::close(0);
            const int c = accept_one(ls);
            check(c > 2, std::string(name) + ": connection " + std::to_string(i) + " got file number " + std::to_string(c));
            check(c <= 2 || open_fd(0), std::string(name) + ": number 0 is left free");
            char ask[4]; (void) !::recv(c, ask, sizeof ask, MSG_WAITALL);
            ::close(0);
            for (size_t at = 0; at < answer.size();) {
                const ssize_t w = ::send(c, answer.data() + at, answer.size() - at, MSG_NOSIGNAL);
                if (w <= 0) break;
                at += size_t(w);
            }
            ::close(c);
        }
    });
    for (int i = 0; i < clients; ++i) {
        const int c = cs[size_t(i)];
        std::string got; char buf[65536];
        if (!::connect(c, reinterpret_cast<sockaddr *>(&a), sizeof a) && ::send(c, "ask\n", 4, MSG_NOSIGNAL) == 4)
            for (ssize_t r; (r = ::recv(c, buf, sizeof buf, 0)) > 0;) got.append(buf, size_t(r));
        check(got == answer, std::string(name) + ": client " + std::to_string(i) + " got " + std::to_string(got.size()) + " of " +
                                 std::to_string(answer.size()) + " bytes");
        ::close(c);
    }
    server.join(); ::close(ls);
}

static void run() {
    // the three numbers are held from the start, a used one is left as it is
    fill_std();  // the test itself may be started with some of them closed
    int keep[2]; if (::pipe(keep)) std::abort();
    ::dup2(keep[1], 1); ::close(keep[1]);  // 1 is the only writer: a replaced stdout reads as the end
    ::close(0);
    tqllm::hold_std_fds();
    check(open_fd(0) && open_fd(1) && open_fd(2), "hold_std_fds leaves a number free");
    check(::write(1, "a", 1) == 1, "hold_std_fds replaced an open stdout");
    char b = 0; check(::read(keep[0], &b, 1) == 1 && b == 'a', "stdout no longer reaches its reader");
    check(tqllm::off_std_fds(-1) == -1 && tqllm::off_std_fds(keep[0]) == keep[0], "off_std_fds changes a number it should leave");
    ::close(keep[0]);

    ::close(0);
    check(tqllm::off_std_fds(0) == -1, "a number that is closed already is handed out as a file");
    fill_std();
#ifdef __linux__
    // dup2 is interrupted once, or never works: closing the moved file has to be the end of it, number 0 must not keep it open
    for (const auto & [error, times] : {std::pair{EINTR, 1}, std::pair{EIO, 1 << 30}}) {
        int p[2]; if (::pipe2(p, O_NONBLOCK)) std::abort();
        ::close(0);
        if (::fcntl(p[1], F_DUPFD, 0) != 0) std::abort();
        ::close(p[1]);
        dup2_error = error; dup2_times = times;
        const int moved = tqllm::off_std_fds(0);
        dup2_times = 0;
        ::close(moved);
        char c; check(moved > 2 && ::read(p[0], &c, 1) == 0, "dup2 failed with " + std::to_string(error) + ": number 0 keeps the file open");
        ::close(p[0]); fill_std();
    }
#endif

    const auto listen_on = [](int fd) {
        sockaddr_in a{}; a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        return fd >= 0 && !::bind(fd, reinterpret_cast<sockaddr *>(&a), sizeof a) && !::listen(fd, 8) ? fd : -1;
    };
    fill_std();
    // seen in WSL 2: the listener is on a higher number, the connection gets 0
    serve_with_stray_closes("server", [&] { return listen_on(tqnet::socket(AF_INET, SOCK_STREAM, 0)); }, [](int s) { return tqnet::accept(s); });
    ::close(0);  // here the listener would get it too
    serve_with_stray_closes("multi-GPU link", [&] { return listen_on(int(tqllm::sock::tcp())); }, [](int s) { return int(tqllm::sock::accept(s)); });

    // a model file opened after a stray close outlives the next one
    fill_std();
    char path[] = "/tmp/tqllm-std-fds-XXXXXX"; const int f = ::mkstemp(path);
    if (f < 0 || ::write(f, "model", 5) != 5) std::abort();
    ::close(f); ::close(0);
    tqllm::os::ReadFile file(path);
    ::close(0);
    char got[5] = {};
    check(file.ok() && file.read_at(got, 5, 0) && std::string(got, 5) == "model", "a model file is lost to a stray close");
    ::unlink(path);
}
#endif

int main() {
#ifndef _WIN32
    const pid_t child = ::fork();  // it closes its own 0 and 1, not the test program's
    if (!child) { run(); std::fflush(stderr); std::_Exit(failed ? 1 : 0); }
    int status = 1; ::waitpid(child, &status, 0);
    failed += !(WIFEXITED(status) && WEXITSTATUS(status) == 0);
#else
    check(tqllm::off_std_fds(0) == 0, "Windows: numbers are left alone");
#endif
    std::puts(failed ? "std_fds: FAILED" : "std_fds: ok");
    return failed ? 1 : 0;
}
