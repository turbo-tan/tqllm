#include "tp_comm_internal.hpp"
#include "platform/sock.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {
namespace {

void cck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("tp: ") + what + ": " + cudaGetErrorString(e));
}

struct ScopedDevice {
    int prev = -1;
    bool restore = false;
    explicit ScopedDevice(int target) {
        if (cudaGetDevice(&prev) == cudaSuccess && prev != target) {
            cck(cudaSetDevice(target), "switching CUDA device");
            restore = true;
        }
    }
    ~ScopedDevice() {
        if (restore && prev >= 0) {
            (void) cudaSetDevice(prev);
        }
    }
    ScopedDevice(const ScopedDevice &) = delete;
    ScopedDevice & operator=(const ScopedDevice &) = delete;
};

struct HostPipe {
    std::mutex m;
    std::condition_variable cv;
    std::deque<char> q;

    void push(const void * buf, size_t bytes) {
        if (!bytes) return;
        const auto * p = static_cast<const char *>(buf);
        std::lock_guard<std::mutex> lk(m);
        q.insert(q.end(), p, p + bytes);
        cv.notify_all();
    }
    void pop(void * buf, size_t bytes, const std::atomic<bool> & aborted) {
        if (!bytes) return;
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return q.size() >= bytes || aborted.load(std::memory_order_acquire); });
        if (aborted.load(std::memory_order_acquire))
            throw std::runtime_error("tp: another rank went away");
        auto * out = static_cast<char *>(buf);
        for (size_t i = 0; i < bytes; ++i) {
            out[i] = q.front();
            q.pop_front();
        }
    }
};

struct GatherBatch {
    std::mutex m;
    std::condition_variable cv;
    int arrived = 0;
    size_t bytes = 0;
    std::vector<char> data;
};

struct XferSlot {
    bool src_posted = false;
    bool dst_posted = false;
    bool copy_enqueued = false;
    const void * src = nullptr;
    void * dst = nullptr;
    size_t src_bytes = 0;
    size_t dst_bytes = 0;
    int src_dev = 0;
    int dst_dev = 0;
    int dst_rank = 0;
    cudaEvent_t src_ready = nullptr;
    cudaEvent_t copy_done = nullptr;
};

struct PeerChan {
    std::mutex m;
    std::condition_variable cv;
    uint64_t send_seq = 0;
    uint64_t recv_seq = 0;
    uint64_t base_seq = 0;
    std::deque<std::shared_ptr<XferSlot>> slots;

    std::shared_ptr<XferSlot> slot_for(uint64_t seq) {
        const size_t idx = size_t(seq - base_seq);
        while (slots.size() <= idx) slots.push_back(std::make_shared<XferSlot>());
        return slots[idx];
    }
    void trim_locked() {
        while (!slots.empty() && slots.front()->src_posted && slots.front()->dst_posted) {
            slots.pop_front();
            ++base_seq;
        }
    }
};

struct RetiredEvents {
    int src_rank = -1;
    cudaEvent_t src_ready = nullptr;
    int dst_rank = -1;
    cudaEvent_t copy_done = nullptr;
};

struct InProcGroup {
    explicit InProcGroup(std::vector<int> devs)
        : world(int(devs.size())), devices(std::move(devs)),
          to_follower(size_t(world)), to_root(size_t(world)),
          chan(size_t(world) * size_t(world)), ev_pool(size_t(world)) {}

    ~InProcGroup() {
        int saved = -1;
        const bool have_saved = (cudaGetDevice(&saved) == cudaSuccess);
        for (const auto & r : retired) {
            if (r.src_ready && r.src_rank >= 0 && r.src_rank < world) {
                (void) cudaSetDevice(devices[size_t(r.src_rank)]);
                (void) cudaEventDestroy(r.src_ready);
            }
            if (r.copy_done && r.dst_rank >= 0 && r.dst_rank < world) {
                (void) cudaSetDevice(devices[size_t(r.dst_rank)]);
                (void) cudaEventDestroy(r.copy_done);
            }
        }
        retired.clear();
        for (int r = 0; r < world; ++r) {
            if (ev_pool[size_t(r)].empty()) continue;
            (void) cudaSetDevice(devices[size_t(r)]);
            for (cudaEvent_t ev : ev_pool[size_t(r)]) (void) cudaEventDestroy(ev);
            ev_pool[size_t(r)].clear();
        }
        if (have_saved && saved >= 0) (void) cudaSetDevice(saved);
        (void) cudaGetLastError();
    }

    PeerChan & channel(int src, int dst) { return chan[size_t(src) * size_t(world) + size_t(dst)]; }

    cudaEvent_t acquire_event(int rank) {
        const int dev = devices[size_t(rank)];
        std::lock_guard<std::mutex> lk(ev_mu);
        for (auto it = retired.begin(); it != retired.end();) {
            cudaEvent_t probe = it->copy_done ? it->copy_done : it->src_ready;
            if (!probe || cudaEventQuery(probe) == cudaSuccess) {
                if (it->src_ready) ev_pool[size_t(it->src_rank)].push_back(it->src_ready);
                if (it->copy_done) ev_pool[size_t(it->dst_rank)].push_back(it->copy_done);
                it = retired.erase(it);
            } else {
                (void) cudaGetLastError();
                ++it;
            }
        }
        auto & pool = ev_pool[size_t(rank)];
        if (!pool.empty()) {
            cudaEvent_t ev = pool.back();
            pool.pop_back();
            return ev;
        }
        ScopedDevice sd(dev);
        cudaEvent_t ev = nullptr;
        cck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "creating peer sync event");
        return ev;
    }

    void retire(int src_rank, cudaEvent_t src_ready, int dst_rank, cudaEvent_t copy_done) {
        std::lock_guard<std::mutex> lk(ev_mu);
        retired.push_back({src_rank, src_ready, dst_rank, copy_done});
    }

    void notify_all_shutdown() noexcept {
        aborted.store(true, std::memory_order_release);
        for (auto & p : to_follower) {
            std::lock_guard<std::mutex> lk(p.m);
            p.cv.notify_all();
        }
        for (auto & p : to_root) {
            std::lock_guard<std::mutex> lk(p.m);
            p.cv.notify_all();
        }
        for (auto & c : chan) {
            std::lock_guard<std::mutex> lk(c.m);
            c.cv.notify_all();
        }
        // Swap gathers out before locking batch->m because ctl_all_gather locks batch->m before gather_mu.
        std::map<uint64_t, std::shared_ptr<GatherBatch>> pending_gathers;
        {
            std::lock_guard<std::mutex> lk(gather_mu);
            pending_gathers.swap(gathers);
        }
        for (const auto & kv : pending_gathers) {
            std::lock_guard<std::mutex> lk(kv.second->m);
            kv.second->cv.notify_all();
        }
    }

    int world = 0;
    std::vector<int> devices;
    std::atomic<bool> aborted{false};
    std::vector<HostPipe> to_follower;
    std::vector<HostPipe> to_root;
    std::vector<PeerChan> chan;
    std::mutex gather_mu;
    std::map<uint64_t, std::shared_ptr<GatherBatch>> gathers;
    std::mutex ev_mu;
    std::vector<std::vector<cudaEvent_t>> ev_pool;
    std::deque<RetiredEvents> retired;
};

class InProcTransport final : public TpComm::Transport {
public:
    InProcTransport(int rank, std::shared_ptr<InProcGroup> grp)
        : rank_(rank), dev_(grp->devices[size_t(rank)]), g_(std::move(grp)) {}

    void all_reduce_sum(float * x, size_t n, cudaStream_t s) override {
        live();
        if (n == 0) return;
        std::vector<float> mine(n);
        {
            ScopedDevice sd(dev_);
            cck(cudaMemcpyAsync(mine.data(), x, n * sizeof(float), cudaMemcpyDeviceToHost, s), "all-reduce D2H");
            cck(cudaStreamSynchronize(s), "all-reduce D2H sync");
        }
        std::vector<float> all(size_t(g_->world) * n);
        ctl_all_gather(mine.data(), all.data(), n * sizeof(float));
        std::vector<float> sum(n, 0.0f);
        for (int r = 0; r < g_->world; ++r) {
            const float * row = all.data() + size_t(r) * n;
            for (size_t i = 0; i < n; ++i) sum[i] += row[i];
        }
        ScopedDevice sd(dev_);
        cck(cudaMemcpyAsync(x, sum.data(), n * sizeof(float), cudaMemcpyHostToDevice, s), "all-reduce H2D");
        cck(cudaStreamSynchronize(s), "all-reduce H2D sync");
    }

    void broadcast(void * buf, size_t bytes, int root, cudaStream_t s) override {
        live();
        check_rank(root, "broadcast root");
        if (rank_ == root) {
            group_begin();
            for (int r = 0; r < g_->world; ++r)
                if (r != root) send(buf, bytes, r, s);
            group_end();
        } else {
            recv(buf, bytes, root, s);
        }
    }

    void all_gather(const void * sendp, void * recvp, size_t bytes, cudaStream_t s) override {
        live();
        auto * out = static_cast<char *>(recvp);
        if (bytes > 0) {
            ScopedDevice sd(dev_);
            cck(cudaMemcpyAsync(out + size_t(rank_) * bytes, sendp, bytes, cudaMemcpyDeviceToDevice, s), "all-gather own");
        }
        group_begin();
        for (int r = 0; r < g_->world; ++r) {
            if (r == rank_) continue;
            send(sendp, bytes, r, s);
            recv(out + size_t(r) * bytes, bytes, r, s);
        }
        group_end();
    }

    void send(const void * buf, size_t bytes, int peer, cudaStream_t s) override {
        live();
        check_peer(peer, "send");
        PendingOp op{};
        op.is_send = true;
        op.src = buf;
        op.bytes = bytes;
        op.peer = peer;
        op.stream = s;
        if (group_depth_ > 0) pending_.push_back(op);
        else run_ops({op});
    }

    void recv(void * buf, size_t bytes, int peer, cudaStream_t s) override {
        live();
        check_peer(peer, "recv");
        PendingOp op{};
        op.is_send = false;
        op.dst = buf;
        op.bytes = bytes;
        op.peer = peer;
        op.stream = s;
        if (group_depth_ > 0) pending_.push_back(op);
        else run_ops({op});
    }

    void group_begin() override {
        live();
        ++group_depth_;
    }

    void group_end() override {
        if (group_depth_ <= 0) throw std::logic_error("tp: group_end without group_begin");
        if (--group_depth_ > 0) return;
        std::vector<PendingOp> ops;
        ops.swap(pending_);
        if (!ops.empty()) run_ops(ops);
    }

    bool alive() const noexcept override { return !g_->aborted.load(std::memory_order_acquire); }

    void shutdown() noexcept override { g_->notify_all_shutdown(); }

    void ctl_send(const void * buf, size_t bytes) override {
        live();
        if (rank_ == 0) {
            for (int r = 1; r < g_->world; ++r) g_->to_follower[size_t(r)].push(buf, bytes);
        } else {
            g_->to_root[size_t(rank_)].push(buf, bytes);
        }
    }

    void ctl_recv(void * buf, size_t bytes) override {
        live();
        if (rank_ == 0 && g_->world != 2)
            throw std::logic_error("tp: with more than two ranks rank 0 gathers (ctl_all_gather)");
        if (rank_ == 0) g_->to_root[1].pop(buf, bytes, g_->aborted);
        else g_->to_follower[size_t(rank_)].pop(buf, bytes, g_->aborted);
    }

    void ctl_all_gather(const void * mine, void * all, size_t bytes) override {
        live();
        const uint64_t gen = gather_gen_++;
        std::shared_ptr<GatherBatch> batch;
        try {
            std::lock_guard<std::mutex> lk(g_->gather_mu);
            live();
            auto it = g_->gathers.find(gen);
            if (it == g_->gathers.end()) {
                auto created = std::make_shared<GatherBatch>();
                if (bytes > 0 && size_t(g_->world) > created->data.max_size() / bytes)
                    throw std::length_error("tp: ctl_all_gather size overflow");
                created->bytes = bytes;
                created->data.resize(size_t(g_->world) * bytes);
                it = g_->gathers.emplace(gen, std::move(created)).first;
            }
            batch = it->second;
        } catch (...) {
            g_->notify_all_shutdown();
            throw;
        }
        if (batch->bytes != bytes) {
            g_->notify_all_shutdown();
            throw std::runtime_error("tp: ctl_all_gather size mismatch (" + std::to_string(batch->bytes) +
                                     " vs " + std::to_string(bytes) + ")");
        }
        {
            std::unique_lock<std::mutex> lk(batch->m);
            if (bytes > 0) std::memcpy(batch->data.data() + size_t(rank_) * bytes, mine, bytes);
            if (++batch->arrived == g_->world) {
                {
                    std::lock_guard<std::mutex> glk(g_->gather_mu);
                    g_->gathers.erase(gen);
                }
                batch->cv.notify_all();
            } else {
                batch->cv.wait(lk, [&] {
                    return batch->arrived == g_->world || g_->aborted.load(std::memory_order_acquire);
                });
            }
        }
        live();
        if (bytes > 0) std::memcpy(all, batch->data.data(), size_t(g_->world) * bytes);
    }

    int local_ranks() const override { return g_->world; }
    int local_downstream() const override { return g_->world - 1 - rank_; }

private:
    struct PendingOp {
        bool is_send = false;
        const void * src = nullptr;
        void * dst = nullptr;
        size_t bytes = 0;
        int peer = -1;
        cudaStream_t stream = nullptr;
    };

    void live() const {
        if (g_->aborted.load(std::memory_order_acquire)) throw std::runtime_error("tp: another rank went away");
    }
    void check_rank(int r, const char * what) const {
        if (r < 0 || r >= g_->world) throw std::invalid_argument(std::string("tp: invalid ") + what);
    }
    void check_peer(int peer, const char * what) const {
        if (peer < 0 || peer >= g_->world || peer == rank_)
            throw std::invalid_argument(std::string("tp: invalid ") + what + " peer " + std::to_string(peer));
    }

    void run_ops(const std::vector<PendingOp> & ops) {
        struct Posted {
            bool is_send = false;
            std::shared_ptr<XferSlot> slot;
            PeerChan * chan = nullptr;
            cudaEvent_t src_ready = nullptr;
            int peer = -1;
        };
        std::vector<Posted> posted;
        posted.reserve(ops.size());
        // Phase 1: publish every send/recv descriptor in FIFO order before waiting on any peer.
        for (const auto & op : ops) {
            if (op.is_send) {
                cudaEvent_t src_ready = g_->acquire_event(rank_);
                cck(cudaEventRecord(src_ready, op.stream), "recording peer send event");
                PeerChan & c = g_->channel(rank_, op.peer);
                std::shared_ptr<XferSlot> slot;
                {
                    std::lock_guard<std::mutex> lk(c.m);
                    slot = c.slot_for(c.send_seq++);
                    slot->src = op.src;
                    slot->src_bytes = op.bytes;
                    slot->src_dev = dev_;
                    slot->src_ready = src_ready;
                    slot->src_posted = true;
                    c.trim_locked();
                    c.cv.notify_all();
                }
                posted.push_back({true, std::move(slot), &c, src_ready, op.peer});
            } else {
                PeerChan & c = g_->channel(op.peer, rank_);
                std::shared_ptr<XferSlot> slot;
                {
                    std::lock_guard<std::mutex> lk(c.m);
                    slot = c.slot_for(c.recv_seq++);
                    slot->dst = op.dst;
                    slot->dst_bytes = op.bytes;
                    slot->dst_dev = dev_;
                    slot->dst_rank = rank_;
                    slot->dst_posted = true;
                    c.trim_locked();
                    c.cv.notify_all();
                }
                posted.push_back({false, std::move(slot), &c, nullptr, op.peer});
            }
        }
        // Phase 2A: execute receives once the matching send descriptor has arrived.
        for (size_t i = 0; i < ops.size(); ++i) {
            if (ops[i].is_send) continue;
            const auto & op = ops[i];
            PeerChan & c = *posted[i].chan;
            const auto & slot = posted[i].slot;
            {
                std::unique_lock<std::mutex> lk(c.m);
                c.cv.wait(lk, [&] { return slot->src_posted || g_->aborted.load(std::memory_order_acquire); });
            }
            if (g_->aborted.load(std::memory_order_acquire)) return;
            if (slot->src_bytes != op.bytes) {
                g_->notify_all_shutdown();
                throw std::runtime_error("tp: recv size mismatch (" + std::to_string(slot->src_bytes) +
                                         " vs " + std::to_string(op.bytes) + ")");
            }
            cck(cudaStreamWaitEvent(op.stream, slot->src_ready, 0), "waiting for peer send ready");
            if (op.bytes > 0) {
                if (slot->src_dev == dev_) {
                    ScopedDevice sd(dev_);
                    cck(cudaMemcpyAsync(op.dst, slot->src, op.bytes, cudaMemcpyDeviceToDevice, op.stream),
                        "same-device peer copy");
                } else {
                    cck(cudaMemcpyPeerAsync(op.dst, dev_, slot->src, slot->src_dev, op.bytes, op.stream),
                        "peer device copy");
                }
            }
            cudaEvent_t copy_done = g_->acquire_event(rank_);
            cck(cudaEventRecord(copy_done, op.stream), "recording peer recv complete");
            {
                std::lock_guard<std::mutex> lk(c.m);
                slot->copy_done = copy_done;
                slot->copy_enqueued = true;
                c.cv.notify_all();
            }
        }
        // Phase 2B: keep each sender's stream ordered after the receiver's copy_done event.
        for (size_t i = 0; i < ops.size(); ++i) {
            if (!ops[i].is_send) continue;
            const auto & op = ops[i];
            PeerChan & c = *posted[i].chan;
            const auto & slot = posted[i].slot;
            {
                std::unique_lock<std::mutex> lk(c.m);
                c.cv.wait(lk, [&] { return slot->copy_enqueued || g_->aborted.load(std::memory_order_acquire); });
            }
            if (g_->aborted.load(std::memory_order_acquire)) {
                g_->retire(rank_, posted[i].src_ready, -1, nullptr);
                return;
            }
            cck(cudaStreamWaitEvent(op.stream, slot->copy_done, 0), "waiting for peer recv complete");
            g_->retire(rank_, posted[i].src_ready, slot->dst_rank, slot->copy_done);
        }
    }

    int rank_ = 0;
    int dev_ = 0;
    std::shared_ptr<InProcGroup> g_;
    uint64_t gather_gen_ = 0;
    int group_depth_ = 0;
    std::vector<PendingOp> pending_;
};

}  // namespace

TpComm::TpComm(int rank, int world, std::unique_ptr<Transport> tr, std::vector<Model::RankDevice> ranks)
    : tr_(std::move(tr)), rank_(rank), world_(world), ranks_(std::move(ranks)) {}

TpComm::~TpComm() = default;

Model::RankDevice TpComm::probe_local_rank(int rank, int dev) {
    Model::RankDevice info;
    info.rank = rank;
    info.host = sock::hostname();
    if (dev < 0) return info;
    char pci[32]{};
    if (cudaDeviceGetPCIBusId(pci, sizeof pci, dev) == cudaSuccess) {
        info.bus.assign(pci, size_t(std::find(pci, pci + sizeof pci, '\0') - pci));
    } else {
        (void) cudaGetLastError();
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        info.name.assign(prop.name, size_t(std::find(prop.name, prop.name + sizeof prop.name, '\0') - prop.name));
        info.total_bytes = uint64_t(prop.totalGlobalMem);
    } else {
        (void) cudaGetLastError();
    }
    return info;
}

void TpComm::set_layer_range(int rank, uint32_t lo, uint32_t hi) {
    for (auto & r : ranks_) {
        if (r.rank == rank) {
            r.layer_start = lo;
            r.layer_end = hi;
            return;
        }
    }
}

std::vector<std::shared_ptr<TpComm>> TpComm::make_inproc(const std::vector<int> & devices) {
    const int world = int(devices.size());
    if (world < 2 || world > kMaxRanks)
        throw std::invalid_argument("tp: in-process split requires 2 .. " + std::to_string(kMaxRanks) + " devices");
    int count = 0;
    cck(cudaGetDeviceCount(&count), "querying CUDA device count");
    for (int d : devices) {
        if (d < 0 || d >= count)
            throw std::invalid_argument("tp: invalid CUDA device index " + std::to_string(d));
    }
    int saved = -1;
    const bool have_saved = (cudaGetDevice(&saved) == cudaSuccess);
    for (int i = 0; i < world; ++i) {
        for (int j = 0; j < world; ++j) {
            if (devices[size_t(i)] == devices[size_t(j)]) continue;
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, devices[size_t(i)], devices[size_t(j)]) == cudaSuccess && can) {
                cck(cudaSetDevice(devices[size_t(i)]), "setting device for peer access");
                const cudaError_t pe = cudaDeviceEnablePeerAccess(devices[size_t(j)], 0);
                if (pe == cudaErrorPeerAccessAlreadyEnabled) (void) cudaGetLastError();
                else if (pe != cudaSuccess) (void) cudaGetLastError();
            } else {
                (void) cudaGetLastError();
            }
        }
    }
    if (have_saved && saved >= 0) (void) cudaSetDevice(saved);

    std::vector<Model::RankDevice> ranks;
    ranks.reserve(size_t(world));
    for (int r = 0; r < world; ++r) ranks.push_back(probe_local_rank(r, devices[size_t(r)]));

    auto grp = std::make_shared<InProcGroup>(devices);
    std::vector<std::shared_ptr<TpComm>> comms;
    comms.reserve(size_t(world));
    for (int r = 0; r < world; ++r)
        comms.emplace_back(new TpComm(r, world, std::make_unique<InProcTransport>(r, grp), ranks));
    return comms;
}

void TpComm::all_reduce_sum(float * x, size_t n, cudaStream_t s) { tr_->all_reduce_sum(x, n, s); }
void TpComm::broadcast(void * buf, size_t bytes, int root, cudaStream_t s) { tr_->broadcast(buf, bytes, root, s); }
void TpComm::all_gather(const void * sendp, void * recvp, size_t bytes, cudaStream_t s) { tr_->all_gather(sendp, recvp, bytes, s); }
void TpComm::send(const void * buf, size_t bytes, int peer, cudaStream_t s) { tr_->send(buf, bytes, peer, s); }
void TpComm::recv(void * buf, size_t bytes, int peer, cudaStream_t s) { tr_->recv(buf, bytes, peer, s); }
void TpComm::group_begin() { tr_->group_begin(); }
void TpComm::group_end() { tr_->group_end(); }
bool TpComm::alive() const noexcept { return tr_ && tr_->alive(); }
void TpComm::shutdown() noexcept { if (tr_) tr_->shutdown(); }
void TpComm::mark_clean_stop() noexcept { if (tr_) tr_->mark_clean_stop(); }
void TpComm::ctl_send(const void * buf, size_t bytes) { tr_->ctl_send(buf, bytes); }
void TpComm::ctl_recv(void * buf, size_t bytes) { tr_->ctl_recv(buf, bytes); }
void TpComm::ctl_all_gather(const void * mine, void * all, size_t bytes) { tr_->ctl_all_gather(mine, all, bytes); }
int TpComm::local_ranks() const { return tr_->local_ranks(); }
int TpComm::local_downstream() const { return tr_->local_downstream(); }

}  // namespace tqllm
