#pragma once
// Multi-GPU / multi-box ranks: either one process per GPU over NCCL/TCP or multiple local GPUs in one process.
#include "tqllm/model.hpp"
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tqllm {
class TpComm {
public:
    static constexpr int kMaxRanks = 8;
    // Multi-process: rank 0 listens on port; every other rank connects to peer:port. All ranks must use the same protocol.
    TpComm(int rank, int world, const std::string & peer, int port, const std::string & protocol = {});
    // In-process: creates `devices.size()` endpoints sharing direct peer transfers and host control queues.
    static std::vector<std::shared_ptr<TpComm>> make_inproc(const std::vector<int> & devices);
    ~TpComm();
    TpComm(const TpComm &) = delete;
    TpComm & operator=(const TpComm &) = delete;
    int rank() const { return rank_; }
    int world() const { return world_; }
    void all_reduce_sum(float * x, size_t n, cudaStream_t s);
    void broadcast(void * buf, size_t bytes, int root, cudaStream_t s);
    // (max value, index) over ranks for each of n rows: vi [n][2] floats (value, index as float), replaced in place
    void all_gather(const void * send, void * recv, size_t bytes_per_rank, cudaStream_t s);
    // point to point (pipeline / layer split): rank `peer` posts the matching recv / send on its stream
    void send(const void * buf, size_t bytes, int peer, cudaStream_t s);
    void recv(void * buf, size_t bytes, int peer, cudaStream_t s);
    // the sends / recvs between group_begin and group_end go as one operation (both ranks post theirs in any order)
    void group_begin();
    bool alive() const noexcept;  // false once the communicator is no longer usable
    void shutdown() noexcept;  // control link loss wakes both ranks and aborts their device communication
    void mark_clean_stop() noexcept;  // allow collective ncclCommDestroy on normal teardown; default is abort
    void group_end();
    // host control channel: rank 0's ctl_send goes to every other rank (layer split: each engine call,
    // src/engine/lockstep.hpp), another rank's to rank 0; ctl_recv is the reverse (rank 0 receives this way only with two ranks)
    void ctl_send(const void * buf, size_t bytes);
    void ctl_recv(void * buf, size_t bytes);
    // every rank's `bytes` in rank order into `all` (world x bytes), on every rank
    void ctl_all_gather(const void * mine, void * all, size_t bytes);
    int local_ranks() const;  // ranks on this machine (they share its RAM)
    int local_downstream() const;  // ranks > rank() on this machine
    const std::vector<Model::RankDevice> & ranks() const { return ranks_; }
    void set_layer_range(int rank, uint32_t lo, uint32_t hi);
    static Model::RankDevice probe_local_rank(int rank, int dev);
    struct Transport;
private:
    TpComm(int rank, int world, std::unique_ptr<Transport> tr, std::vector<Model::RankDevice> ranks);
    std::unique_ptr<Transport> tr_;
    int rank_ = 0, world_ = 1;
    std::vector<Model::RankDevice> ranks_;
};
}  // namespace tqllm
