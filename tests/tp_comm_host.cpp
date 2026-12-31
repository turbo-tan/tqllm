// Multi-process host-TCP TpComm test (src/core/tp_comm_host.cpp): two ranks as two processes (one process per rank, as
// tqserve runs them) on one GPU. With `--peer-bin PATH`, pairs this binary with PATH in both rank orders to exercise
// automatic NCCL / host-TCP fallback across mixed builds. Checks send / recv (small and larger than staging), broadcast,
// all_gather and all_reduce_sum against host values, eagerly and replayed from a captured CUDA graph.
#include "../src/core/tp_comm.hpp"
#include "../src/core/tp_comm_rules.hpp"
#include "test_port.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

static int failures = 0;
static void check(bool ok, const char * what) { if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; } }
static bool same(const std::vector<float> & a, const std::vector<float> & b, const char * what) {
    for (size_t i = 0; i < a.size() && i < b.size(); ++i)
        if (a[i] != b[i]) { std::fprintf(stderr, "%s: first difference at %zu of %zu: %g vs %g\n", what, i, a.size(), a[i], b[i]); return false; }
    return a.size() == b.size();
}

static std::vector<float> pattern(size_t n, int seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = float((i * 7919u + unsigned(seed) * 104729u) % 1000u) * 0.25f - 100.f;
    return v;
}

// test data to the device; the device sync orders it before the ops on the test's stream (a pageable cudaMemcpy may return
// before its copy lands, and need not order with other streams)
static void up(float * d, const std::vector<float> & v) {
    cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
}

static int rank_main(int rank, int port) {
    using tqllm::TpComm;
    TpComm tp(rank, 2, "127.0.0.1", port);
    cudaStream_t s;
    cudaStreamCreate(&s);
    const int other = 1 - rank;
    for (size_t n : {size_t(1000), size_t(20) << 20}) {  // 4 KB, then 80 MB (more than one staging piece)
        float * d = nullptr;
        cudaMalloc(&d, n * 4);
        const auto mine = pattern(n, rank), theirs = pattern(n, other);
        std::vector<float> got(n);
        // rank 0 sends first, then receives
        up(d, mine);
        if (rank == 0) { tp.send(d, n * 4, other, s); tp.recv(d, n * 4, other, s); }
        else { tp.recv(d, n * 4, other, s); tp.send(d, n * 4, other, s); }
        cudaStreamSynchronize(s);
        cudaMemcpy(got.data(), d, n * 4, cudaMemcpyDeviceToHost);
        // rank 1 echoed rank 0's values back; rank 1 received rank 0's
        check(same(got, pattern(n, 0), "round trip"), "send / recv round trip");
        // all_reduce: the sum on both ranks, the same bits
        up(d, mine);
        tp.all_reduce_sum(d, n, s);
        cudaStreamSynchronize(s);
        cudaMemcpy(got.data(), d, n * 4, cudaMemcpyDeviceToHost);
        const auto a = pattern(n, 0), b = pattern(n, 1);
        bool ok = true;
        for (size_t i = 0; i < n && ok; ++i) ok = got[i] == a[i] + b[i];
        check(ok, "all_reduce_sum");
        cudaFree(d);
    }
    {   // broadcast from rank 1, all_gather
        const size_t n = 4096;
        float * d = nullptr; float * g = nullptr;
        cudaMalloc(&d, n * 4); cudaMalloc(&g, 2 * n * 4);
        const auto mine = pattern(n, 10 + rank);
        up(d, mine);
        tp.all_gather(d, g, n * 4, s);
        tp.broadcast(d, n * 4, 1, s);
        cudaStreamSynchronize(s);
        std::vector<float> all(2 * n), b(n);
        cudaMemcpy(all.data(), g, 2 * n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), d, n * 4, cudaMemcpyDeviceToHost);
        check(std::vector<float>(all.begin(), all.begin() + n) == pattern(n, 10) &&
              std::vector<float>(all.begin() + n, all.end()) == pattern(n, 11), "all_gather");
        check(b == pattern(n, 11), "broadcast");
        cudaFree(d); cudaFree(g);
    }
    {   // a captured graph replays the same exchange (rank 0 -> 1) three times
        const size_t n = 2048;
        float * d = nullptr;
        cudaMalloc(&d, n * 4);
        cudaGraph_t gr; cudaGraphExec_t ge;
        cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        if (rank == 0) tp.send(d, n * 4, other, s); else tp.recv(d, n * 4, other, s);
        cudaStreamEndCapture(s, &gr);
        check(cudaGraphInstantiate(&ge, gr, 0) == cudaSuccess, "graph instantiate");
        for (int k = 0; k < 3; ++k) {
            if (rank == 0) up(d, pattern(n, 20 + k));
            cudaGraphLaunch(ge, s);
            cudaStreamSynchronize(s);
            if (rank == 1) {
                std::vector<float> got(n);
                cudaMemcpy(got.data(), d, n * 4, cudaMemcpyDeviceToHost);
                check(same(got, pattern(n, 20 + k), "graph"), "graph replay send / recv");
            }
        }
        cudaGraphExecDestroy(ge); cudaGraphDestroy(gr); cudaFree(d);
    }
    // ctl channel last: both ranks agree they finished
    int done = failures, peer_done = -1;
    tp.ctl_send(&done, sizeof done);
    tp.ctl_recv(&peer_done, sizeof peer_done);
    check(peer_done == 0, "the other rank passed");
    if (rank == 0) {
        uint32_t * token = nullptr;
        cudaMalloc(&token, sizeof(*token));
        tp.broadcast(token, sizeof(*token), 1, s);  // the peer closes instead of furnishing a token
        tp.ctl_send(&done, sizeof done);
        check(cudaStreamSynchronize(s) == cudaSuccess && !tp.alive(), "a receive released by shutdown leaves the transport unavailable");
        cudaFree(token);
    } else {
        tp.ctl_recv(&peer_done, sizeof peer_done);
        tp.shutdown();
    }
    cudaStreamDestroy(s);
    std::printf("rank %d: %s\n", rank, failures ? "FAIL" : "ok");
    return failures ? 1 : 0;
}

static std::string quote_cmd_bin(const char * bin) {
#ifdef _WIN32
    return std::string("\"") + bin + "\"";
#else
    std::string out = "'";
    for (const char * p = bin; *p; ++p) {
        if (*p == '\'') out += "'\\''";
        else out += *p;
    }
    out += "'";
    return out;
#endif
}

static int run_pair(const char * bin0, const char * bin1, int port) {
    auto cmd = [&](const char * bin, int r) {
        std::string c = quote_cmd_bin(bin) + " " + std::to_string(r) + " " + std::to_string(port);
#ifdef _WIN32
        c = "\"" + c + "\"";  // cmd /c drops one outer pair of quotes
#endif
        return c;
    };
    int rc[2] = {-1, -1};
    std::thread r1([&] { rc[1] = std::system(cmd(bin1, 1).c_str()); });
    rc[0] = std::system(cmd(bin0, 0).c_str());
    r1.join();
    std::printf("tp_comm_host (port %d): rank 0 %s, rank 1 %s\n", port, rc[0] ? "FAIL" : "ok", rc[1] ? "FAIL" : "ok");
    return rc[0] || rc[1] ? 1 : 0;
}

static int rank_abort_main(int rank, int port, bool clean_stop) {
    if (cudaSetDevice(rank) != cudaSuccess) {
        std::fprintf(stderr, "rank %d: cudaSetDevice(%d) failed\n", rank, rank);
        return 1;
    }
    try {
        tqllm::TpComm tp(rank, 2, "127.0.0.1", port);
        if (clean_stop) {
            uint32_t mine = uint32_t(rank);
            uint32_t all[2] = {};
            tp.ctl_all_gather(&mine, all, sizeof mine);
            tp.mark_clean_stop();
            return 0;
        }
        if (rank == 1) {
            uint32_t mine = 1;
            uint32_t all[2] = {};
            try {
                tp.ctl_all_gather(&mine, all, sizeof mine);
            } catch (const std::exception &) {
                return 0;
            }
            std::fprintf(stderr, "rank 1: expected ctl_all_gather to fail when rank 0 aborted\n");
            return 1;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        throw std::runtime_error(tqllm::format_card_oom_error(0, 0, "abort-on-throw"));
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return rank == 0 && !clean_stop ? 0 : 1;
    }
}

#ifndef _WIN32
static int run_abort_pair(const char * bin, int port, bool clean_stop, const char * label) {
    const std::string err0 = std::filesystem::temp_directory_path() /
                             ("tp_comm_abort_" + std::to_string(::getpid()) + "_" + std::to_string(port) + "_r0.err");
    auto spawn = [&](int rank, const char * err_path) -> pid_t {
        const pid_t pid = ::fork();
        if (pid == 0) {
            if (err_path) {
                const int fd = ::open(err_path, O_CREAT | O_TRUNC | O_WRONLY, 0600);
                if (fd >= 0) {
                    ::dup2(fd, STDERR_FILENO);
                    ::close(fd);
                }
            }
            const std::string r_s = std::to_string(rank);
            const std::string p_s = std::to_string(port);
            const char * flag = clean_stop ? "--clean-rank" : "--abort-rank";
            char * const args[] = {const_cast<char *>(bin), const_cast<char *>(flag),
                                   const_cast<char *>(r_s.c_str()), const_cast<char *>(p_s.c_str()), nullptr};
            ::execv(bin, args);
            ::_exit(127);
        }
        return pid;
    };
    const pid_t p0 = spawn(0, err0.c_str());
    const pid_t p1 = spawn(1, nullptr);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    int st0 = -1, st1 = -1;
    bool d0 = (p0 < 0), d1 = (p1 < 0), timed_out = false;
    while (!d0 || !d1) {
        if (!d0) {
            const pid_t w = ::waitpid(p0, &st0, WNOHANG);
            if (w == p0) d0 = true;
        }
        if (!d1) {
            const pid_t w = ::waitpid(p1, &st1, WNOHANG);
            if (w == p1) d1 = true;
        }
        if (d0 && d1) break;
        if (std::chrono::steady_clock::now() >= deadline) {
            timed_out = true;
            if (!d0) ::kill(p0, SIGKILL);
            if (!d1) ::kill(p1, SIGKILL);
            if (!d0) ::waitpid(p0, &st0, 0);
            if (!d1) ::waitpid(p1, &st1, 0);
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    std::string r0_err;
    if (FILE * f = std::fopen(err0.c_str(), "rb")) {
        char buf[1024];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) r0_err.append(buf, n);
        std::fclose(f);
    }
    std::error_code ec;
    std::filesystem::remove(err0, ec);
    const bool ok0 = d0 && p0 > 0 && WIFEXITED(st0) && WEXITSTATUS(st0) == 0;
    const bool ok1 = d1 && p1 > 0 && WIFEXITED(st1) && WEXITSTATUS(st1) == 0;
    const bool msg_ok = clean_stop ||
                        (r0_err.find("out of memory") != std::string::npos &&
                         r0_err.find("too little free memory") != std::string::npos);
    std::printf("%s (port %d): %s (r0=%d r1=%d timeout=%d)\n", label, port,
                (!timed_out && ok0 && ok1 && msg_ok) ? "ok" : "FAIL", ok0, ok1, timed_out);
    if (!msg_ok) std::fprintf(stderr, "FAIL: rank 0 stderr missing OOM text: %s\n", r0_err.c_str());
    return (!timed_out && ok0 && ok1 && msg_ok) ? 0 : 1;
}
#endif

int main(int argc, char ** argv) {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev < 1) { std::printf("no CUDA device: skipped\n"); return 77; }
    if (argc == 4 && std::string_view(argv[1]) == "--abort-rank")
        return rank_abort_main(std::atoi(argv[2]), std::atoi(argv[3]), false);
    if (argc == 4 && std::string_view(argv[1]) == "--clean-rank")
        return rank_abort_main(std::atoi(argv[2]), std::atoi(argv[3]), true);
    const bool abort_mode = argc == 2 && std::string_view(argv[1]) == "--abort-on-throw";
    if (abort_mode) {
#ifdef _WIN32
        std::printf("abort-on-throw: skipped on Windows\n");
        return 77;
#else
        if (dev < 2) { std::printf("abort-on-throw: fewer than 2 CUDA devices: skipped\n"); return 77; }
        const int base_port = 20000 + int(std::chrono::steady_clock::now().time_since_epoch().count() % 11000);
        const int p0 = tqllm::test_port_from(base_port);
        const int r_abort = run_abort_pair(argv[0], p0, false, "tp_comm_nccl_abort");
        const int p1 = tqllm::test_port_from(p0 + 1);
        const int r_clean = run_abort_pair(argv[0], p1, true, "tp_comm_nccl_clean");
        return r_abort || r_clean ? 1 : 0;
#endif
    }
    const bool mixed = argc == 3 && std::string_view(argv[1]) == "--peer-bin";
    if (argc == 3 && !mixed) return rank_main(std::atoi(argv[1]), std::atoi(argv[2]));
    if (argc != 1 && !mixed) {
        std::fprintf(stderr, "usage: %s [--peer-bin PATH | --abort-on-throw | RANK PORT]\n", argv[0]);
        return 2;
    }
    const int base_port = 20000 + int(std::chrono::steady_clock::now().time_since_epoch().count() % 11000);
    if (mixed) {
        if (!std::filesystem::exists(argv[2])) {
            std::fprintf(stderr, "FAIL: peer binary not found: %s\n", argv[2]);
            return 1;
        }
        // Test mixed-build negotiation in both rank orders (argv[0] as rank 0, then peer as rank 0).
        const int p0 = tqllm::test_port_from(base_port);
        const int r_ab = run_pair(argv[0], argv[2], p0);
        const int p1 = tqllm::test_port_from(p0 + 1);
        const int r_ba = run_pair(argv[2], argv[0], p1);
        return r_ab || r_ba ? 1 : 0;
    }
    return run_pair(argv[0], argv[0], tqllm::test_port_from(base_port));
}
