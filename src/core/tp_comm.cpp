#include "tp_comm_internal.hpp"
#include "ctl_star.hpp"

#include <nccl.h>

#include "platform/sock.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

#ifndef TQLLM_COMMIT
#define TQLLM_COMMIT "dev"
#endif

namespace tqllm {
namespace {
void nck(ncclResult_t r, const char * what) {
    if (r != ncclSuccess) throw std::runtime_error(std::string("tp: ") + what + ": " + ncclGetErrorString(r));
}

class NcclTransport final : public TpComm::Transport {
public:
    NcclTransport(int rank, int world, const std::string & peer, int port, const std::string & protocol)
        : rank_(rank), world_(world) {
        ncclUniqueId id{};
        std::vector<char> blob;
        if (rank == 0) {
            nck(ncclGetUniqueId(&id), "unique id");
            blob.assign(reinterpret_cast<const char *>(&id), reinterpret_cast<const char *>(&id) + sizeof id);
        }
        int nv = 0; ncclGetVersion(&nv);
        std::string tag = std::string(TQLLM_COMMIT) + "/nccl" + std::to_string(nv);
        if (!protocol.empty()) tag += "/" + protocol;
        ctl = std::make_unique<CtlStar>(rank, world, peer, port, blob, tag);
        if (blob.size() != sizeof id) throw std::runtime_error("tp: bad bootstrap id from rank 0");
        std::memcpy(&id, blob.data(), sizeof id);
        nck(ncclCommInitRank(&comm, world, id, rank), "comm init");
        watchdog = std::thread([this] {
            const std::vector<std::intptr_t> fds = ctl->fds();
            while (!stop) {
                if (!sock::hung_up(fds.data(), fds.size(), 1000) || stop) continue;
                std::fprintf(stderr, "tp: a rank went away; aborting the communicator\n");
                aborted = true;
                ncclCommAbort(comm);
                comm = nullptr;
                ctl->shutdown_all();
                return;
            }
        });
    }
    ~NcclTransport() override {
        stop = true;
        if (watchdog.joinable()) watchdog.join();
        if (comm) {
            if (aborted) ncclCommAbort(comm);
            else ncclCommDestroy(comm);
        }
    }
    void live() const { if (aborted) throw std::runtime_error("tp: another rank went away"); }
    void all_reduce_sum(float * x, size_t n, cudaStream_t s) override {
        live();
        nck(ncclAllReduce(x, x, n, ncclFloat, ncclSum, comm, s), "all-reduce");
    }
    void broadcast(void * buf, size_t bytes, int root, cudaStream_t s) override {
        live();
        nck(ncclBroadcast(buf, buf, bytes, ncclUint8, root, comm, s), "broadcast");
    }
    void all_gather(const void * sendp, void * recvp, size_t bytes, cudaStream_t s) override {
        live();
        nck(ncclAllGather(sendp, recvp, bytes, ncclUint8, comm, s), "all-gather");
    }
    void send(const void * buf, size_t bytes, int peer, cudaStream_t s) override {
        live();
        nck(ncclSend(buf, bytes, ncclUint8, peer, comm, s), "send");
    }
    void recv(void * buf, size_t bytes, int peer, cudaStream_t s) override {
        live();
        nck(ncclRecv(buf, bytes, ncclUint8, peer, comm, s), "recv");
    }
    void group_begin() override { nck(ncclGroupStart(), "group start"); }
    void group_end() override { nck(ncclGroupEnd(), "group end"); }
    bool alive() const noexcept override { return !aborted; }
    void shutdown() noexcept override {
        aborted = true;
        ctl->shutdown_all();
    }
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
    ncclComm_t comm = nullptr;
    std::unique_ptr<CtlStar> ctl;
    // a rank that dies (killed, out of memory) must not leave the others spinning in a collective: the watchdog sees a
    // control connection hang up, aborts the communicator (the pending NCCL call returns an error) and closes the other
    // links, so every remaining rank sees it too
    std::atomic<bool> stop{false}, aborted{false};
    std::thread watchdog;
};
}  // namespace

TpComm::TpComm(int rank, int world, const std::string & peer, int port, const std::string & protocol)
    : rank_(rank), world_(world) {
    if (world < 2 || world > kMaxRanks || rank < 0 || rank >= world)
        throw std::invalid_argument("tp: rank " + std::to_string(rank) + " of " + std::to_string(world) +
                                    " (2 .. " + std::to_string(kMaxRanks) + " ranks)");
    tr_ = std::make_unique<NcclTransport>(rank, world, peer, port, protocol);
}
}  // namespace tqllm
