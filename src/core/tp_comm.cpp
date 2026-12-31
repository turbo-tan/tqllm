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
            for (;;) {
                if (sock::hung_up(fds.data(), fds.size(), 100)) {
                    // Honor peer hangup even while stopping, up until ncclCommDestroy begins.
                    if (in_destroy_.load() || aborted.load()) return;
                    std::fprintf(stderr, "tp: a rank went away; aborting the communicator\n");
                    aborted.store(true);
                    ctl->shutdown_all();
                    abort_comm_once();
                    return;
                }
                if (stop.load()) return;
            }
        });
    }
    ~NcclTransport() override {
        TpTeardownAction action = choose_nccl_teardown(
            aborted.load(), clean_stop_.load(), std::uncaught_exceptions(), uncaught_at_ctor_);
        {
            std::lock_guard<std::mutex> lk(comm_mu_);
            if (in_flight_ > 0 || abort_sent_) action = TpTeardownAction::Abort;
        }
        if (action == TpTeardownAction::Destroy) {
            // Confirm every peer also entered a clean stop and did not die or choose abort.
            // If a peer drops or aborts, ctl->all_gather fails (or the watchdog shuts ctl down) and we abort.
            try {
                const uint8_t ready = 1;
                std::vector<uint8_t> all_ready(static_cast<size_t>(world_), 0);
                ctl->all_gather(&ready, all_ready.data(), sizeof ready);
                for (uint8_t v : all_ready) {
                    if (v != 1) {
                        action = TpTeardownAction::Abort;
                        break;
                    }
                }
            } catch (...) {
                action = TpTeardownAction::Abort;
            }
        }
        const std::vector<std::intptr_t> fds = ctl->fds();
        if (action == TpTeardownAction::Abort || aborted.load() || sock::hung_up(fds.data(), fds.size(), 0)) {
            aborted.store(true);
            ctl->shutdown_all();
            stop.store(true);
            if (watchdog.joinable()) watchdog.join();
            abort_comm_once();
            return;
        }
        in_destroy_.store(true);
        stop.store(true);
        if (watchdog.joinable()) watchdog.join();
        if (aborted.load() || sock::hung_up(fds.data(), fds.size(), 0)) {
            aborted.store(true);
            ctl->shutdown_all();
            abort_comm_once();
            return;
        }
        ncclComm_t c = nullptr;
        {
            std::lock_guard<std::mutex> lk(comm_mu_);
            if (abort_sent_ || in_flight_ > 0 || !comm) {
                aborted.store(true);
            } else {
                c = std::exchange(comm, nullptr);
            }
        }
        if (c) ncclCommDestroy(c);
        else abort_comm_once();
    }
    struct CommLease {
        NcclTransport & self;
        ncclComm_t c = nullptr;
        explicit CommLease(NcclTransport & s) : self(s) {
            std::lock_guard<std::mutex> lk(self.comm_mu_);
            if (self.aborted.load() || self.abort_sent_ || !self.comm)
                throw std::runtime_error("tp: another rank went away");
            ++self.in_flight_;
            c = self.comm;
        }
        ~CommLease() {
            std::lock_guard<std::mutex> lk(self.comm_mu_);
            --self.in_flight_;
        }
        CommLease(const CommLease &) = delete;
        CommLease & operator=(const CommLease &) = delete;
    };
    void abort_comm_once() noexcept {
        ncclComm_t c = nullptr;
        {
            std::lock_guard<std::mutex> lk(comm_mu_);
            aborted.store(true);
            if (abort_sent_ || !comm) return;
            abort_sent_ = true;
            c = std::exchange(comm, nullptr);
        }
        // Call ncclCommAbort outside comm_mu_ (and without waiting for in_flight_ == 0) so a blocking collective
        // stuck waiting on a dead peer cannot deadlock the abort. Note: blocking-mode NCCL does not formally
        // guarantee concurrency safety between ncclCommAbort and an in-flight collective; switching to
        // ncclConfig_t{blocking=0} + ncclCommGetAsyncError is the full fix in a follow-up.
        ncclCommAbort(c);
    }
    void all_reduce_sum(float * x, size_t n, cudaStream_t s) override {
        CommLease lease(*this);
        nck(ncclAllReduce(x, x, n, ncclFloat, ncclSum, lease.c, s), "all-reduce");
    }
    void broadcast(void * buf, size_t bytes, int root, cudaStream_t s) override {
        CommLease lease(*this);
        nck(ncclBroadcast(buf, buf, bytes, ncclUint8, root, lease.c, s), "broadcast");
    }
    void all_gather(const void * sendp, void * recvp, size_t bytes, cudaStream_t s) override {
        CommLease lease(*this);
        nck(ncclAllGather(sendp, recvp, bytes, ncclUint8, lease.c, s), "all-gather");
    }
    void send(const void * buf, size_t bytes, int peer, cudaStream_t s) override {
        CommLease lease(*this);
        nck(ncclSend(buf, bytes, ncclUint8, peer, lease.c, s), "send");
    }
    void recv(void * buf, size_t bytes, int peer, cudaStream_t s) override {
        CommLease lease(*this);
        nck(ncclRecv(buf, bytes, ncclUint8, peer, lease.c, s), "recv");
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
    bool abort_sent_ = false;
    int in_flight_ = 0;
    std::unique_ptr<CtlStar> ctl;
    // a rank that dies (killed, out of memory) must not leave the others spinning in a collective: the watchdog sees a
    // control connection hang up, aborts the communicator (the pending NCCL call returns an error) and closes the other
    // links, so every remaining rank sees it too
    int uncaught_at_ctor_ = std::uncaught_exceptions();
    std::atomic<bool> stop{false}, aborted{false}, clean_stop_{false}, in_destroy_{false};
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
