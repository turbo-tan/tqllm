// Multi-process host-TCP TpComm test (src/core/tp_comm_host.cpp): two ranks as two processes (one process per rank, as
// tqserve runs them) on one GPU. With `--peer-bin PATH`, pairs this binary with PATH in both rank orders to exercise
// automatic NCCL / host-TCP fallback across mixed builds. Checks send / recv (small and larger than staging), broadcast,
// all_gather and all_reduce_sum against host values, eagerly and replayed from a captured CUDA graph.
#include "../src/core/tp_comm.hpp"
#include "test_port.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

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

int main(int argc, char ** argv) {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev < 1) { std::printf("no CUDA device: skipped\n"); return 77; }
    const bool mixed = argc == 3 && std::string_view(argv[1]) == "--peer-bin";
    if (argc == 3 && !mixed) return rank_main(std::atoi(argv[1]), std::atoi(argv[2]));
    if (argc != 1 && !mixed) {
        std::fprintf(stderr, "usage: %s [--peer-bin PATH | RANK PORT]\n", argv[0]);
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
