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
#include <functional>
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
    check(tp.ranks().size() == 2, "two rank infos gathered");
    if (tp.ranks().size() == 2) {
        check(tp.ranks()[0].rank == 0 && tp.ranks()[1].rank == 1, "rank indices");
        check(!tp.ranks()[0].host.empty() && !tp.ranks()[1].host.empty(), "rank hosts");
        check(!tp.ranks()[0].bus.empty() && !tp.ranks()[1].bus.empty(), "rank PCI bus IDs");
        check(!tp.ranks()[0].name.empty() && !tp.ranks()[1].name.empty(), "rank device names");
        check(tp.ranks()[0].total_bytes > 0 && tp.ranks()[1].total_bytes > 0, "rank total VRAM");
    }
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
    {   // grouped multi-buffer send/recv (coalesced into one host callback per direction), eager + nested + captured graph
        constexpr size_t kParts = 6;
        const size_t sizes[kParts] = {64, 4, 256, 16, 1024, 33};
        float * sbufs[kParts] = {};
        float * rbufs[kParts] = {};
        for (size_t i = 0; i < kParts; ++i) {
            cudaMalloc(&sbufs[i], sizes[i] * sizeof(float));
            cudaMalloc(&rbufs[i], sizes[i] * sizeof(float));
            // Distinct patterns per rank and poisoned recv buffers (valid on both HostTransport and NCCL).
            up(sbufs[i], pattern(sizes[i], (rank == 0 ? 30 : 90) + int(i)));
            up(rbufs[i], pattern(sizes[i], 200 + int(i)));
        }
        // Eager grouped bidirectional exchange with nested group_begin/group_end and a 0-byte transfer.
        tp.group_begin();
        tp.group_begin();
        for (size_t i = 0; i < kParts; ++i) tp.send(sbufs[i], sizes[i] * sizeof(float), other, s);
        tp.send(sbufs[0], 0, other, s);
        tp.group_end();
        for (size_t i = 0; i < kParts; ++i) tp.recv(rbufs[i], sizes[i] * sizeof(float), other, s);
        tp.recv(rbufs[0], 0, other, s);
        tp.group_end();
        cudaStreamSynchronize(s);
        for (size_t i = 0; i < kParts; ++i) {
            std::vector<float> got(sizes[i]);
            cudaMemcpy(got.data(), rbufs[i], sizes[i] * sizeof(float), cudaMemcpyDeviceToHost);
            check(same(got, pattern(sizes[i], (other == 0 ? 30 : 90) + int(i)), "grouped eager"),
                  "grouped bidirectional send / recv");
        }
        // Captured graph with coalesced multi-buffer send/recv (verify coalesced node count <= kParts + 1) replayed 3 times.
        cudaGraph_t gr; cudaGraphExec_t ge;
        cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        tp.group_begin();
        for (size_t i = 0; i < kParts; ++i) {
            if (rank == 0) tp.send(sbufs[i], sizes[i] * sizeof(float), other, s);
            else tp.recv(rbufs[i], sizes[i] * sizeof(float), other, s);
        }
        tp.group_end();
        cudaStreamEndCapture(s, &gr);
        size_t n_nodes = 0;
        check(cudaGraphGetNodes(gr, nullptr, &n_nodes) == cudaSuccess && n_nodes > 0 && n_nodes <= kParts + 1,
              "grouped graph coalesces 6 buffers into <= 7 nodes (1 host callback on HostTransport)");
#ifndef TQLLM_HAS_NCCL
        check(n_nodes == kParts + 1, "HostTransport grouped graph has exactly kParts memcpy + 1 host callback node");
#endif
        const bool is_host_tp = (n_nodes == kParts + 1);
        check(cudaGraphInstantiate(&ge, gr, 0) == cudaSuccess, "grouped graph instantiate");
        for (int k = 0; k < 3; ++k) {
            if (rank == 0) {
                for (size_t i = 0; i < kParts; ++i) up(sbufs[i], pattern(sizes[i], 50 + k * 10 + int(i)));
            } else {
                for (size_t i = 0; i < kParts; ++i) up(rbufs[i], pattern(sizes[i], 250 + k * 10 + int(i)));
            }
            cudaGraphLaunch(ge, s);
            cudaStreamSynchronize(s);
            if (rank == 1) {
                for (size_t i = 0; i < kParts; ++i) {
                    std::vector<float> got(sizes[i]);
                    cudaMemcpy(got.data(), rbufs[i], sizes[i] * sizeof(float), cudaMemcpyDeviceToHost);
                    check(same(got, pattern(sizes[i], 50 + k * 10 + int(i)), "grouped graph"), "grouped graph replay");
                }
            }
        }
        cudaGraphExecDestroy(ge); cudaGraphDestroy(gr);

        // Captured graph with two consecutive grouped flushes (send then recv on disjoint buffers) replayed twice.
        cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        tp.group_begin();
        for (size_t i = 0; i < 3; ++i) tp.send(sbufs[i], sizes[i] * sizeof(float), other, s);
        for (size_t i = 0; i < 3; ++i) tp.recv(rbufs[i], sizes[i] * sizeof(float), other, s);
        tp.group_end();
        cudaStreamEndCapture(s, &gr);
        check(cudaGraphInstantiate(&ge, gr, 0) == cudaSuccess, "multi-flush grouped graph instantiate");
        for (int k = 0; k < 2; ++k) {
            for (size_t i = 0; i < 3; ++i) {
                up(sbufs[i], pattern(sizes[i], (rank == 0 ? 110 : 150) + k * 10 + int(i)));
                up(rbufs[i], pattern(sizes[i], 290 + k * 10 + int(i)));
            }
            cudaGraphLaunch(ge, s);
            cudaStreamSynchronize(s);
            for (size_t i = 0; i < 3; ++i) {
                std::vector<float> got(sizes[i]);
                cudaMemcpy(got.data(), rbufs[i], sizes[i] * sizeof(float), cudaMemcpyDeviceToHost);
                check(same(got, pattern(sizes[i], (other == 0 ? 110 : 150) + k * 10 + int(i)), "multi-flush graph"),
                      "multi-flush grouped graph replay");
            }
        }
        cudaGraphExecDestroy(ge); cudaGraphDestroy(gr);

        // Grouped transfer exceeding kStage (2 x 36 MiB = 72 MiB > 64 MiB kStage) auto-flushes consecutively and reuses staging.
        {
            constexpr size_t kBigFloats = 9u << 20;  // 36 MiB
            float * b0 = nullptr, * b1 = nullptr;
            cudaMalloc(&b0, kBigFloats * sizeof(float));
            cudaMalloc(&b1, kBigFloats * sizeof(float));
            up(b0, pattern(kBigFloats, rank == 0 ? 410 : 450));
            up(b1, pattern(kBigFloats, rank == 0 ? 430 : 460));
            tp.group_begin();
            if (rank == 0) {
                tp.send(b0, kBigFloats * sizeof(float), other, s);
                tp.send(b1, kBigFloats * sizeof(float), other, s);
            } else {
                tp.recv(b0, kBigFloats * sizeof(float), other, s);
                tp.recv(b1, kBigFloats * sizeof(float), other, s);
            }
            tp.group_end();
            cudaStreamSynchronize(s);
            if (rank == 1) {
                std::vector<float> g0(kBigFloats), g1(kBigFloats);
                cudaMemcpy(g0.data(), b0, kBigFloats * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(g1.data(), b1, kBigFloats * sizeof(float), cudaMemcpyDeviceToHost);
                check(same(g0, pattern(kBigFloats, 410), "grouped >kStage 0") &&
                          same(g1, pattern(kBigFloats, 430), "grouped >kStage 1"),
                      "grouped >kStage (72 MiB > 64 MiB) auto-flush reuses staging cleanly");
            }
            cudaFree(b0); cudaFree(b1);
        }

        // HostTransport-specific cross-stream staging fence (skipped on NCCL, which forbids concurrent streams per comm):
        // 1) eager cross-stream after group_end + destroyed last_s handle;
        // 2) captured multi-stream fork/join spanning two separate groups;
        // 3) grouped P2P on s1 followed by all_reduce_sum on s2 with distinguishable payloads;
        // 4) grouped captured all_reduce_sum resize rejection resets group_depth_ cleanly.
        if (is_host_tp) {
            cudaStream_t s1 = nullptr, s2 = nullptr;
            cudaEvent_t user_ev = nullptr, join_ev = nullptr;
            cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
            cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking);
            cudaEventCreateWithFlags(&user_ev, cudaEventDisableTiming);
            cudaEventCreateWithFlags(&join_ev, cudaEventDisableTiming);

            // (1) Eager cross-stream staging fence + destroyed prior stream handle.
            up(sbufs[4], pattern(sizes[4], 510 + rank));
            up(sbufs[2], pattern(sizes[2], 520 + rank));
            up(sbufs[0], pattern(sizes[0], 525 + rank));
            up(rbufs[4], pattern(sizes[4], 530));
            up(rbufs[2], pattern(sizes[2], 540));
            up(rbufs[0], pattern(sizes[0], 545));
            tp.group_begin();
            if (rank == 0) tp.send(sbufs[4], sizes[4] * sizeof(float), other, s1);
            else tp.recv(rbufs[4], sizes[4] * sizeof(float), other, s1);
            cudaEventRecord(user_ev, s1);
            cudaStreamWaitEvent(s2, user_ev, 0);
            tp.group_end();
            if (rank == 0) tp.send(sbufs[2], sizes[2] * sizeof(float), other, s2);
            else tp.recv(rbufs[2], sizes[2] * sizeof(float), other, s2);
            cudaStreamSynchronize(s1);
            cudaStreamSynchronize(s2);
            // Destroy s2 while l.{out,in}_stream points to s2, then send/recv on s (must never dereference destroyed s2).
            cudaStreamDestroy(s2);
            s2 = nullptr;
            if (rank == 0) tp.send(sbufs[0], sizes[0] * sizeof(float), other, s);
            else tp.recv(rbufs[0], sizes[0] * sizeof(float), other, s);
            cudaStreamSynchronize(s);
            if (rank == 1) {
                std::vector<float> g4(sizes[4]), g2(sizes[2]), g0(sizes[0]);
                cudaMemcpy(g4.data(), rbufs[4], sizes[4] * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(g2.data(), rbufs[2], sizes[2] * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(g0.data(), rbufs[0], sizes[0] * sizeof(float), cudaMemcpyDeviceToHost);
                check(same(g4, pattern(sizes[4], 510), "cross-stream 0") &&
                          same(g2, pattern(sizes[2], 520), "cross-stream 1") &&
                          same(g0, pattern(sizes[0], 525), "cross-stream destroyed"),
                      "cross-stream eager staging fences cleanly even after destroyed last_s");
            }

            // (2) Captured multi-stream fork/join graph spanning two separate groups, replayed twice.
            cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking);
            cudaGraph_t fgr = nullptr; cudaGraphExec_t fge = nullptr;
            cudaStreamBeginCapture(s1, cudaStreamCaptureModeThreadLocal);
            tp.group_begin();
            if (rank == 0) tp.send(sbufs[4], sizes[4] * sizeof(float), other, s1);
            else tp.recv(rbufs[4], sizes[4] * sizeof(float), other, s1);
            cudaEventRecord(user_ev, s1);
            cudaStreamWaitEvent(s2, user_ev, 0);
            tp.group_end();
            tp.group_begin();
            if (rank == 0) tp.send(sbufs[2], sizes[2] * sizeof(float), other, s2);
            else tp.recv(rbufs[2], sizes[2] * sizeof(float), other, s2);
            tp.group_end();
            cudaEventRecord(join_ev, s2);
            cudaStreamWaitEvent(s1, join_ev, 0);
            check(cudaStreamEndCapture(s1, &fgr) == cudaSuccess, "fork/join grouped graph capture");
            check(cudaGraphInstantiate(&fge, fgr, 0) == cudaSuccess, "fork/join grouped graph instantiate");
            for (int k = 0; k < 2; ++k) {
                up(sbufs[4], pattern(sizes[4], 610 + k * 20 + rank));
                up(sbufs[2], pattern(sizes[2], 620 + k * 20 + rank));
                up(rbufs[4], pattern(sizes[4], 630 + k));
                up(rbufs[2], pattern(sizes[2], 640 + k));
                cudaGraphLaunch(fge, s1);
                cudaStreamSynchronize(s1);
                if (rank == 1) {
                    std::vector<float> g4(sizes[4]), g2(sizes[2]);
                    cudaMemcpy(g4.data(), rbufs[4], sizes[4] * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(g2.data(), rbufs[2], sizes[2] * sizeof(float), cudaMemcpyDeviceToHost);
                    check(same(g4, pattern(sizes[4], 610 + k * 20), "fork/join graph 0") &&
                              same(g2, pattern(sizes[2], 620 + k * 20), "fork/join graph 1"),
                          "captured multi-stream fork/join graph orders staging across groups");
                }
            }
            cudaGraphExecDestroy(fge); cudaGraphDestroy(fgr);

            // (3) Grouped P2P on s1 followed by all_reduce_sum on s2 (collective must not overtake deferred P2P).
            {
                const size_t rn = sizes[3];  // 16 floats (already <= red_n warmed at line 46)
                float * rbuf = nullptr;
                cudaMalloc(&rbuf, rn * sizeof(float));
                const auto p2p_pat = pattern(sizes[4], 710);
                const auto red_mine = pattern(rn, 720 + rank);
                const auto red_theirs = pattern(rn, 720 + other);
                std::vector<float> red_want(rn);
                for (size_t i = 0; i < rn; ++i) red_want[i] = red_mine[i] + red_theirs[i];
                up(sbufs[4], p2p_pat);
                up(rbufs[4], pattern(sizes[4], 730));
                up(rbuf, red_mine);
                tp.group_begin();
                if (rank == 0) tp.send(sbufs[4], sizes[4] * sizeof(float), other, s1);
                else tp.recv(rbufs[4], sizes[4] * sizeof(float), other, s1);
                cudaEventRecord(user_ev, s1);
                cudaStreamWaitEvent(s2, user_ev, 0);
                tp.all_reduce_sum(rbuf, rn, s2);
                tp.group_end();
                cudaStreamSynchronize(s1);
                cudaStreamSynchronize(s2);
                std::vector<float> got_red(rn);
                cudaMemcpy(got_red.data(), rbuf, rn * sizeof(float), cudaMemcpyDeviceToHost);
                check(same(got_red, red_want, "grouped P2P+all_reduce sum"),
                      "grouped cross-stream all_reduce_sum preserves P2P payload ordering");
                if (rank == 1) {
                    std::vector<float> got_p2p(sizes[4]);
                    cudaMemcpy(got_p2p.data(), rbufs[4], sizes[4] * sizeof(float), cudaMemcpyDeviceToHost);
                    check(same(got_p2p, p2p_pat, "grouped P2P+all_reduce p2p"),
                          "grouped cross-stream P2P arrives intact before all_reduce_sum");
                }
                cudaFree(rbuf);
            }

            // (4) Grouped captured all_reduce_sum resize rejection resets group_depth_ cleanly (no stranded buffering).
            {
                const size_t huge_n = (size_t(20) << 20) + 1024u;  // larger than red_n warmed earlier
                bool cap_resize_threw = false;
                cudaGraph_t bad_gr = nullptr;
                cudaStreamBeginCapture(s1, cudaStreamCaptureModeThreadLocal);
                tp.group_begin();
                try {
                    tp.all_reduce_sum(sbufs[0], huge_n, s1);
                } catch (const std::runtime_error &) {
                    cap_resize_threw = true;
                }
                (void)cudaStreamEndCapture(s1, &bad_gr);
                if (bad_gr) cudaGraphDestroy(bad_gr);
                bool extra_end_threw = false;
                try { tp.group_end(); } catch (const std::logic_error &) { extra_end_threw = true; }
                check(cap_resize_threw && extra_end_threw,
                      "grouped captured all_reduce resize throws and resets group_depth_");
                // Subsequent ungrouped small transfer must execute immediately (not stranded inside a group).
                up(sbufs[0], pattern(sizes[0], 770 + rank));
                up(rbufs[0], pattern(sizes[0], 780));
                if (rank == 0) tp.send(sbufs[0], sizes[0] * sizeof(float), other, s);
                else tp.recv(rbufs[0], sizes[0] * sizeof(float), other, s);
                cudaStreamSynchronize(s);
                if (rank == 1) {
                    std::vector<float> got(sizes[0]);
                    cudaMemcpy(got.data(), rbufs[0], sizes[0] * sizeof(float), cudaMemcpyDeviceToHost);
                    check(same(got, pattern(sizes[0], 770), "post-cap-resize send"),
                          "ungrouped small send executes immediately after captured all_reduce rejection");
                }
            }

            cudaEventDestroy(join_ev);
            cudaEventDestroy(user_ev);
            cudaStreamDestroy(s2);
            cudaStreamDestroy(s1);
        }

        // Unmatched group_end() throws std::logic_error on HostTransport.
        if (is_host_tp) {
            bool unmatched_threw = false;
            try { tp.group_end(); } catch (const std::logic_error &) { unmatched_threw = true; }
            check(unmatched_threw, "unmatched group_end throws std::logic_error");
        }

        // Invalid peer as FIRST op inside a group throws and leaves the transport usable ungrouped.
        bool bad_peer_threw = false;
        bool end_after_reset_threw = false;
        tp.group_begin();
        try {
            tp.send(sbufs[0], sizeof(float), 99, s);
            tp.group_end();
        } catch (const std::exception &) {
            bad_peer_threw = true;
            try { tp.group_end(); } catch (const std::exception &) { end_after_reset_threw = true; }
        }
        check(bad_peer_threw, "invalid peer inside group throws");
        if (is_host_tp) check(end_after_reset_threw, "HostTransport resets group depth after mid-group error");
        // Transport must still be usable ungrouped after invalid-peer reset.
        up(sbufs[0], pattern(sizes[0], 310 + rank));
        up(rbufs[0], pattern(sizes[0], 320 + rank));
        if (rank == 0) { tp.send(sbufs[0], sizes[0] * sizeof(float), other, s); tp.recv(rbufs[0], sizes[0] * sizeof(float), other, s); }
        else { tp.recv(rbufs[0], sizes[0] * sizeof(float), other, s); tp.send(sbufs[0], sizes[0] * sizeof(float), other, s); }
        cudaStreamSynchronize(s);
        {
            std::vector<float> got(sizes[0]);
            cudaMemcpy(got.data(), rbufs[0], sizes[0] * sizeof(float), cudaMemcpyDeviceToHost);
            check(same(got, pattern(sizes[0], 310 + other), "post-error ungrouped"),
                  "transport recovers ungrouped after mid-group invalid peer");
        }

        // Partial group submission followed by invalid peer must abort HostTransport and unblock BOTH
        // a peer waiting on data recv AND a peer waiting on ctl_recv() after receiving the committed prefix,
        // plus captured-reduction -> eager-growth -> replay safety on a fresh transport.
        if (is_host_tp) {
            auto open_pair_port = [&](int hint) {
                int p = 0;
                if (rank == 0) { p = tqllm::test_port_from(hint); tp.ctl_send(&p, sizeof p); }
                else tp.ctl_recv(&p, sizeof p);
                return p;
            };
            // Captured P2P -> eager all_reduce growth -> captured all_reduce -> eager all_reduce growth -> graph replay.
            {
                const int p_red = open_pair_port(port + 1);
                TpComm tp_red(rank, 2, "127.0.0.1", p_red);
                const size_t n1 = 256, n2 = 1024, n3 = 4096;
                float * d1 = nullptr; float * d2 = nullptr; float * d3 = nullptr;
                cudaMalloc(&d1, n1 * sizeof(float));
                cudaMalloc(&d2, n2 * sizeof(float));
                cudaMalloc(&d3, n3 * sizeof(float));
                // Capture a P2P-only graph first (must NOT mark reduction buffers as captured).
                cudaGraph_t gr_p2p = nullptr;
                cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
                if (rank == 0) tp_red.send(d1, n1 * sizeof(float), other, s);
                else tp_red.recv(d1, n1 * sizeof(float), other, s);
                cudaStreamEndCapture(s, &gr_p2p);
                cudaGraphDestroy(gr_p2p);
                // Eager growth n1 -> n2 after P2P-only capture.
                up(d1, pattern(n1, 10 + rank));
                tp_red.all_reduce_sum(d1, n1, s);
                up(d2, pattern(n2, 20 + rank));
                tp_red.all_reduce_sum(d2, n2, s);
                cudaStreamSynchronize(s);
                // Capture an all_reduce_sum graph at n2, then grow eagerly to n3 (retires n2's RedBuf).
                cudaGraph_t gr_red = nullptr; cudaGraphExec_t ge_red = nullptr;
                cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
                tp_red.all_reduce_sum(d2, n2, s);
                cudaStreamEndCapture(s, &gr_red);
                check(cudaGraphInstantiate(&ge_red, gr_red, 0) == cudaSuccess, "captured all_reduce instantiate");
                up(d3, pattern(n3, 30 + rank));
                tp_red.all_reduce_sum(d3, n3, s);
                cudaStreamSynchronize(s);
                {
                    std::vector<float> got(n3), want(n3), p0 = pattern(n3, 30), p1 = pattern(n3, 31);
                    for (size_t i = 0; i < n3; ++i) want[i] = p0[i] + p1[i];
                    cudaMemcpy(got.data(), d3, n3 * sizeof(float), cudaMemcpyDeviceToHost);
                    check(same(got, want, "eager all_reduce growth"), "eager all_reduce growth after capture");
                }
                // Replay captured n2 graph twice after eager growth to n3.
                for (int rep = 0; rep < 2; ++rep) {
                    up(d2, pattern(n2, 50 + rep * 10 + rank));
                    cudaGraphLaunch(ge_red, s);
                    cudaStreamSynchronize(s);
                    std::vector<float> got(n2), want(n2), p0 = pattern(n2, 50 + rep * 10), p1 = pattern(n2, 51 + rep * 10);
                    for (size_t i = 0; i < n2; ++i) want[i] = p0[i] + p1[i];
                    cudaMemcpy(got.data(), d2, n2 * sizeof(float), cudaMemcpyDeviceToHost);
                    check(same(got, want, "post-growth captured all_reduce"),
                          "captured all_reduce replays cleanly after eager buffer growth");
                }
                cudaGraphExecDestroy(ge_red);
                cudaGraphDestroy(gr_red);
                cudaFree(d1); cudaFree(d2); cudaFree(d3);
                tp_red.mark_clean_stop();
            }
            // Clean-stop barrier: rank 0 sends its final message, marks clean stop, and exits scope immediately;
            // rank 1 sleeps past the watchdog poll interval before receiving, so ~HostTransport() must wait for rank 1.
            {
                const int p_clean = open_pair_port(port + 2);
                const size_t n_clean = 1024;
                float * dc = nullptr;
                cudaMalloc(&dc, n_clean * sizeof(float));
                {
                    TpComm tp_clean(rank, 2, "127.0.0.1", p_clean);
                    if (rank == 0) {
                        up(dc, pattern(n_clean, 70));
                        tp_clean.send(dc, n_clean * sizeof(float), 1, s);
                        cudaStreamSynchronize(s);
                        tp_clean.mark_clean_stop();
                    } else {
                        std::this_thread::sleep_for(std::chrono::milliseconds(350));
                        bool ok = true;
                        std::vector<float> got(n_clean);
                        try {
                            tp_clean.recv(dc, n_clean * sizeof(float), 0, s);
                            cudaStreamSynchronize(s);
                            cudaMemcpy(got.data(), dc, n_clean * sizeof(float), cudaMemcpyDeviceToHost);
                        } catch (const std::exception &) {
                            ok = false;
                        }
                        check(ok && tp_clean.alive() && same(got, pattern(n_clean, 70), "clean-stop staggered recv"),
                              "clean-stop HostTransport holds link open for lagging peer");
                        tp_clean.mark_clean_stop();
                    }
                }
                cudaFree(dc);
            }
            // Case A: peer queued grouped recv (both slices) before rank 0 triggers partial-submission abort;
            // rank 0 keeps tp2 alive until rank 1 acknowledges observing !tp2.alive() over the independent tp channel.
            {
                const int p2 = open_pair_port(port + 3);
                TpComm tp2(rank, 2, "127.0.0.1", p2);
                int sync_byte = 1;
                if (rank == 0) {
                    tp.ctl_recv(&sync_byte, sizeof sync_byte);  // wait until rank 1 has submitted its grouped recv
                    bool threw = false;
                    tp2.group_begin();
                    tp2.send(sbufs[0], sizes[0] * sizeof(float), 1, s);
                    tp2.recv(rbufs[0], sizes[0] * sizeof(float), 1, s);  // flushes send(0) -> group_submitted_=true
                    try {
                        tp2.send(sbufs[1], sizes[1] * sizeof(float), 99, s);
                    } catch (const std::exception &) {
                        threw = true;
                    }
                    cudaStreamSynchronize(s);
                    check(threw && !tp2.alive(),
                          "partial group submission + invalid peer aborts HostTransport (data peer)");
                    tp.ctl_recv(&sync_byte, sizeof sync_byte);  // keep tp2 alive until rank 1 observes abort
                } else {
                    tp2.group_begin();
                    tp2.recv(rbufs[0], sizes[0] * sizeof(float), 0, s);
                    tp2.recv(rbufs[1], sizes[1] * sizeof(float), 0, s);
                    tp2.group_end();
                    tp.ctl_send(&sync_byte, sizeof sync_byte);  // confirm both recvs queued before rank 0 aborts
                    cudaStreamSynchronize(s);
                    check(!tp2.alive(), "peer data recv unblocks cleanly after partial group submission abort");
                    tp.ctl_send(&sync_byte, sizeof sync_byte);  // release rank 0 to destroy tp2
                }
            }
            // Case B: peer receives the committed prefix and then blocks in ctl_recv(); rank 0 holds tp3 alive
            // until rank 1 confirms ctl_recv() threw, so normal ~CtlStar() destruction cannot mask a missing shutdown.
            {
                const int p3 = open_pair_port(port + 4);
                TpComm tp3(rank, 2, "127.0.0.1", p3);
                int sync_byte = 1;
                if (rank == 0) {
                    up(sbufs[0], pattern(sizes[0], 350));
                    tp3.group_begin();
                    tp3.send(sbufs[0], sizes[0] * sizeof(float), 1, s);
                    tp3.recv(rbufs[0], sizes[0] * sizeof(float), 1, s);  // flushes send(0) -> committed prefix delivered
                    tp.ctl_recv(&sync_byte, sizeof sync_byte);  // wait until rank 1 confirmed prefix receipt
                    bool threw = false;
                    try {
                        tp3.send(sbufs[1], sizes[1] * sizeof(float), 99, s);
                    } catch (const std::exception &) {
                        threw = true;
                    }
                    cudaStreamSynchronize(s);
                    check(threw && !tp3.alive(),
                          "partial group submission + invalid peer aborts HostTransport (ctl peer)");
                    tp.ctl_recv(&sync_byte, sizeof sync_byte);  // keep tp3 alive until rank 1 observes ctl_recv() abort
                } else {
                    up(rbufs[0], pattern(sizes[0], 360));
                    tp3.recv(rbufs[0], sizes[0] * sizeof(float), 0, s);
                    cudaStreamSynchronize(s);
                    {
                        std::vector<float> got(sizes[0]);
                        cudaMemcpy(got.data(), rbufs[0], sizes[0] * sizeof(float), cudaMemcpyDeviceToHost);
                        check(same(got, pattern(sizes[0], 350), "ctl abort committed prefix"),
                              "peer received committed prefix before rank 0 aborted");
                    }
                    tp.ctl_send(&sync_byte, sizeof sync_byte);  // prefix confirmed; now block on tp3.ctl_recv()
                    int ctl_msg = 0;
                    bool ctl_unblocked = false;
                    try {
                        tp3.ctl_recv(&ctl_msg, sizeof ctl_msg);
                    } catch (const std::exception &) {
                        ctl_unblocked = true;
                    }
                    check(ctl_unblocked, "peer blocked in ctl_recv unblocks via abort_transport before tp3 destruction");
                    tp.ctl_send(&sync_byte, sizeof sync_byte);  // release rank 0 to destroy tp3
                }
            }
        }
        for (size_t i = 0; i < kParts; ++i) { cudaFree(sbufs[i]); cudaFree(rbufs[i]); }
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

static int rank_abort_main(int rank, int port, bool clean_stop, int delay_ms = 0) {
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
            if (rank == 1 && delay_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
            }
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
static std::string read_text_and_remove(const std::string & path) {
    std::string out;
    if (FILE * f = std::fopen(path.c_str(), "rb")) {
        char buf[1024];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
        std::fclose(f);
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return out;
}

static bool has_abort_log(const std::string & s) {
    return s.find("a rank went away") != std::string::npos || s.find("aborting") != std::string::npos;
}

static int run_abort_pair(const char * bin, int port, bool clean_stop, const char * flag, const char * label) {
    const std::string base = (std::filesystem::temp_directory_path() /
                              ("tp_comm_abort_" + std::to_string(::getpid()) + "_" + std::to_string(port))).string();
    const std::string err0 = base + "_r0.err";
    const std::string err1 = base + "_r1.err";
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
            char * const args[] = {const_cast<char *>(bin), const_cast<char *>(flag),
                                   const_cast<char *>(r_s.c_str()), const_cast<char *>(p_s.c_str()), nullptr};
            ::execv(bin, args);
            ::_exit(127);
        }
        return pid;
    };
    const pid_t p0 = spawn(0, err0.c_str());
    const pid_t p1 = spawn(1, err1.c_str());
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
    const std::string r0_err = read_text_and_remove(err0);
    const std::string r1_err = read_text_and_remove(err1);
    const bool ok0 = d0 && p0 > 0 && WIFEXITED(st0) && WEXITSTATUS(st0) == 0;
    const bool ok1 = d1 && p1 > 0 && WIFEXITED(st1) && WEXITSTATUS(st1) == 0;
    const bool msg_ok = clean_stop
                            ? (!has_abort_log(r0_err) && !has_abort_log(r1_err))
                            : (r0_err.find("out of memory") != std::string::npos &&
                               r0_err.find("too little free memory") != std::string::npos);
    std::printf("%s (port %d): %s (r0=%d r1=%d timeout=%d)\n", label, port,
                (!timed_out && ok0 && ok1 && msg_ok) ? "ok" : "FAIL", ok0, ok1, timed_out);
    if (!msg_ok) {
        std::fprintf(stderr, "FAIL: %s stderr check failed (r0=%s | r1=%s)\n", label, r0_err.c_str(), r1_err.c_str());
    }
    return (!timed_out && ok0 && ok1 && msg_ok) ? 0 : 1;
}

static int inproc_slow_clean_main(int base_port) {
    auto run_iter = [&](int port, int delay_ms) -> int {
        int rc0 = 1, rc1 = 1;
        auto run_rank = [&](int rank, int & rc) {
            rc = rank_abort_main(rank, port, true, delay_ms);
        };
        std::thread t0(run_rank, 0, std::ref(rc0));
        std::thread t1(run_rank, 1, std::ref(rc1));
        t0.join();
        t1.join();
        return (rc0 || rc1) ? 1 : 0;
    };
    int port = tqllm::test_port_from(base_port);
    if (run_iter(port, 3000) != 0) return 1;
    for (int i = 0; i < 5; ++i) {
        port = tqllm::test_port_from(port + 1);
        if (run_iter(port, 5) != 0) return 1;
    }
    return 0;
}

static int run_inproc_slow_clean(const char * bin, int port) {
    const std::string err_path = (std::filesystem::temp_directory_path() /
                                  ("tp_comm_inproc_" + std::to_string(::getpid()) + "_" + std::to_string(port) + ".err")).string();
    const pid_t pid = ::fork();
    if (pid == 0) {
        const int fd = ::open(err_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
        if (fd >= 0) {
            ::dup2(fd, STDERR_FILENO);
            ::close(fd);
        }
        const std::string p_s = std::to_string(port);
        char * const args[] = {const_cast<char *>(bin), const_cast<char *>("--inproc-slow-clean"),
                               const_cast<char *>(p_s.c_str()), nullptr};
        ::execv(bin, args);
        ::_exit(127);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(25);
    int st = -1;
    bool done = (pid < 0), timed_out = false;
    while (!done) {
        const pid_t w = ::waitpid(pid, &st, WNOHANG);
        if (w == pid) { done = true; break; }
        if (std::chrono::steady_clock::now() >= deadline) {
            timed_out = true;
            ::kill(pid, SIGKILL);
            ::waitpid(pid, &st, 0);
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    const std::string err = read_text_and_remove(err_path);
    const bool ok = done && pid > 0 && WIFEXITED(st) && WEXITSTATUS(st) == 0;
    const bool msg_ok = !has_abort_log(err);
    std::printf("tp_comm_nccl_inproc_slow_clean (port %d): %s (ok=%d timeout=%d)\n", port,
                (!timed_out && ok && msg_ok) ? "ok" : "FAIL", ok, timed_out);
    if (!msg_ok) std::fprintf(stderr, "FAIL: inproc slow clean stderr: %s\n", err.c_str());
    return (!timed_out && ok && msg_ok) ? 0 : 1;
}

static int inproc_seq_clean_main(int base_port) {
    int port = base_port;
    for (int first : {0, 1}) {
        const int second = 1 - first;
        port = tqllm::test_port_from(port + 1);
        std::unique_ptr<tqllm::TpComm> tp[2];
        std::string err[2];
        auto init_rank = [&](int rank) {
            try {
                if (cudaSetDevice(rank) != cudaSuccess) throw std::runtime_error("cudaSetDevice failed");
                tp[size_t(rank)] = std::make_unique<tqllm::TpComm>(rank, 2, "127.0.0.1", port);
            } catch (const std::exception & e) {
                err[size_t(rank)] = e.what();
            }
        };
        std::thread t0(init_rank, 0);
        std::thread t1(init_rank, 1);
        t0.join();
        t1.join();
        if (!err[0].empty() || !err[1].empty()) {
            std::fprintf(stderr, "FAIL: inproc seq clean init (%d -> %d): r0=%s r1=%s\n",
                         first, second, err[0].c_str(), err[1].c_str());
            return 1;
        }
        tp[0]->mark_clean_stop();
        tp[1]->mark_clean_stop();
        if (cudaSetDevice(first) != cudaSuccess) return 1;
        tp[size_t(first)].reset();
        if (cudaSetDevice(second) != cudaSuccess) return 1;
        tp[size_t(second)].reset();
    }
    return 0;
}

static int run_inproc_seq_clean(const char * bin, int port) {
    const std::string err_path = (std::filesystem::temp_directory_path() /
                                  ("tp_comm_inproc_seq_" + std::to_string(::getpid()) + "_" + std::to_string(port) + ".err")).string();
    const pid_t pid = ::fork();
    if (pid == 0) {
        const int fd = ::open(err_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
        if (fd >= 0) {
            ::dup2(fd, STDERR_FILENO);
            ::close(fd);
        }
        const std::string p_s = std::to_string(port);
        char * const args[] = {const_cast<char *>(bin), const_cast<char *>("--inproc-seq-clean"),
                               const_cast<char *>(p_s.c_str()), nullptr};
        ::execv(bin, args);
        ::_exit(127);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    int st = -1;
    bool done = (pid < 0), timed_out = false;
    while (!done) {
        const pid_t w = ::waitpid(pid, &st, WNOHANG);
        if (w == pid) { done = true; break; }
        if (std::chrono::steady_clock::now() >= deadline) {
            timed_out = true;
            ::kill(pid, SIGKILL);
            ::waitpid(pid, &st, 0);
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    (void)read_text_and_remove(err_path);
    const bool ok = done && pid > 0 && WIFEXITED(st) && WEXITSTATUS(st) == 0;
    std::printf("tp_comm_nccl_inproc_seq_clean (port %d): %s (ok=%d timeout=%d)\n", port,
                (!timed_out && ok) ? "ok" : "FAIL", ok, timed_out);
    return (!timed_out && ok) ? 0 : 1;
}
#endif

int main(int argc, char ** argv) {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev < 1) { std::printf("no CUDA device: skipped\n"); return 77; }
    if (argc == 4 && std::string_view(argv[1]) == "--abort-rank")
        return rank_abort_main(std::atoi(argv[2]), std::atoi(argv[3]), false);
    if (argc == 4 && std::string_view(argv[1]) == "--clean-rank")
        return rank_abort_main(std::atoi(argv[2]), std::atoi(argv[3]), true);
    if (argc == 4 && std::string_view(argv[1]) == "--slow-clean-rank")
        return rank_abort_main(std::atoi(argv[2]), std::atoi(argv[3]), true, 3000);
#ifndef _WIN32
    if (argc == 3 && std::string_view(argv[1]) == "--inproc-slow-clean")
        return inproc_slow_clean_main(std::atoi(argv[2]));
    if (argc == 3 && std::string_view(argv[1]) == "--inproc-seq-clean")
        return inproc_seq_clean_main(std::atoi(argv[2]));
#endif
    const bool abort_mode = argc == 2 && std::string_view(argv[1]) == "--abort-on-throw";
    if (abort_mode) {
#ifdef _WIN32
        std::printf("abort-on-throw: skipped on Windows\n");
        return 77;
#else
        if (dev < 2) { std::printf("abort-on-throw: fewer than 2 CUDA devices: skipped\n"); return 77; }
        const int base_port = 20000 + int(std::chrono::steady_clock::now().time_since_epoch().count() % 11000);
        const int p0 = tqllm::test_port_from(base_port);
        const int r_abort = run_abort_pair(argv[0], p0, false, "--abort-rank", "tp_comm_nccl_abort");
        const int p1 = tqllm::test_port_from(p0 + 1);
        const int r_clean = run_abort_pair(argv[0], p1, true, "--clean-rank", "tp_comm_nccl_clean");
        const int p2 = tqllm::test_port_from(p1 + 1);
        const int r_slow = run_abort_pair(argv[0], p2, true, "--slow-clean-rank", "tp_comm_nccl_slow_clean");
        const int p3 = tqllm::test_port_from(p2 + 1);
        const int r_inproc = run_inproc_slow_clean(argv[0], p3);
        const int p4 = tqllm::test_port_from(p3 + 10);
        const int r_inproc_seq = run_inproc_seq_clean(argv[0], p4);
        return (r_abort || r_clean || r_slow || r_inproc || r_inproc_seq) ? 1 : 0;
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
