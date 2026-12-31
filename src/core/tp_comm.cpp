#include "tp_comm_internal.hpp"
#include "tp_comm_rules.hpp"
#include "ctl_star.hpp"

#include <nccl.h>

#include "platform/sock.hpp"

#include <atomic>
#include <cstdio>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace tqllm {
namespace {
void nck(ncclResult_t r, const char * what) {
    if (r != ncclSuccess) throw std::runtime_error(std::string("tp: ") + what + ": " + ncclGetErrorString(r));
}

class NcclTransport final : public TpComm::Transport {
public:
    NcclTransport(int rank, int world, std::unique_ptr<CtlStar> ctl_in)
        : rank_(rank), world_(world), ctl(std::move(ctl_in)) {
        ncclUniqueId id{};
        if (rank == 0) {
            nck(ncclGetUniqueId(&id), "unique id");
            ctl->fan_out(&id, sizeof id);
        } else {
            ctl->recv(0, &id, sizeof id);
        }
        // Barrier across all ranks before entering blocking ncclCommInitRank so a peer drop during ID fan-out wakes everyone.
        const uint8_t ack = 1;
        std::vector<uint8_t> all_ack(static_cast<size_t>(world), 0);
        ctl->all_gather(&ack, all_ack.data(), sizeof ack);
        nck(ncclCommInitRank(&comm, world, id, rank), "comm init");
        watchdog = std::thread([this] {
            const std::vector<std::intptr_t> fds = ctl->fds();
            while (!stop.load()) {
                if (!sock::hung_up(fds.data(), fds.size(), 100) || stop.load()) continue;
                if (aborted.load()) return;
                std::fprintf(stderr, "tp: a rank went away; aborting the communicator\n");
                aborted.store(true);
                ctl->shutdown_all();
                abort_comm_once();
                return;
            }
        });
    }
    ~NcclTransport() override {
        const TpTeardownAction action = choose_nccl_teardown(
            aborted.load(), clean_stop_.load(), std::uncaught_exceptions(), uncaught_at_ctor_);
        stop.store(true);
        if (action == TpTeardownAction::Abort) {
            aborted.store(true);
            ctl->shutdown_all();
        }
        if (watchdog.joinable()) watchdog.join();
        const bool do_abort = (action == TpTeardownAction::Abort) || aborted.load();
        if (ncclComm_t c = take_comm()) {
            if (do_abort) ncclCommAbort(c);
            else ncclCommDestroy(c);
        }
    }
    ncclComm_t take_comm() noexcept {
        std::lock_guard<std::mutex> lk(comm_mu_);
        return std::exchange(comm, nullptr);
    }
    void abort_comm_once() noexcept {
        if (ncclComm_t c = take_comm()) ncclCommAbort(c);
    }
    ncclComm_t live_comm() const {
        if (aborted.load()) throw std::runtime_error("tp: another rank went away");
        std::lock_guard<std::mutex> lk(comm_mu_);
        if (!comm) throw std::runtime_error("tp: another rank went away");
        return comm;
    }
    void all_reduce_sum(float * x, size_t n, cudaStream_t s) override {
        nck(ncclAllReduce(x, x, n, ncclFloat, ncclSum, live_comm(), s), "all-reduce");
    }
    void broadcast(void * buf, size_t bytes, int root, cudaStream_t s) override {
        nck(ncclBroadcast(buf, buf, bytes, ncclUint8, root, live_comm(), s), "broadcast");
    }
    void all_gather(const void * sendp, void * recvp, size_t bytes, cudaStream_t s) override {
        nck(ncclAllGather(sendp, recvp, bytes, ncclUint8, live_comm(), s), "all-gather");
    }
    void send(const void * buf, size_t bytes, int peer, cudaStream_t s) override {
        nck(ncclSend(buf, bytes, ncclUint8, peer, live_comm(), s), "send");
    }
    void recv(void * buf, size_t bytes, int peer, cudaStream_t s) override {
        nck(ncclRecv(buf, bytes, ncclUint8, peer, live_comm(), s), "recv");
    }
    void group_begin() override { nck(ncclGroupStart(), "group start"); }
    void group_end() override { nck(ncclGroupEnd(), "group end"); }
    bool alive() const noexcept override { return !aborted.load(); }
    void shutdown() noexcept override {
        aborted.store(true);
        ctl->shutdown_all();
        abort_comm_once();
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
    mutable std::mutex comm_mu_;
    ncclComm_t comm = nullptr;
    std::unique_ptr<CtlStar> ctl;
    // a rank that dies (killed, out of memory) must not leave the others spinning in a collective: the watchdog sees a
    // control connection hang up, aborts the communicator (the pending NCCL call returns an error) and closes the other
    // links, so every remaining rank sees it too
    int uncaught_at_ctor_ = std::uncaught_exceptions();
    std::atomic<bool> stop{false}, aborted{false}, clean_stop_{false};
    std::thread watchdog;
};
}  // namespace

int32_t nccl_transport_version() noexcept {
    int nv = 0;
    return (ncclGetVersion(&nv) == ncclSuccess && nv > 0) ? int32_t(nv) : 0;
}

std::unique_ptr<TpComm::Transport> make_nccl_transport(int rank, int world, std::unique_ptr<CtlStar> ctl) {
    return std::make_unique<NcclTransport>(rank, world, std::move(ctl));
}
}  // namespace tqllm
