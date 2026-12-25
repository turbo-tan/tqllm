#pragma once
// Internal transport interface shared by NCCL, host-TCP, and in-process TpComm backends.
#include "tp_comm.hpp"

namespace tqllm {
struct TpComm::Transport {
    virtual ~Transport() = default;
    virtual void all_reduce_sum(float * x, size_t n, cudaStream_t s) = 0;
    virtual void broadcast(void * buf, size_t bytes, int root, cudaStream_t s) = 0;
    virtual void all_gather(const void * send, void * recv, size_t bytes_per_rank, cudaStream_t s) = 0;
    virtual void send(const void * buf, size_t bytes, int peer, cudaStream_t s) = 0;
    virtual void recv(void * buf, size_t bytes, int peer, cudaStream_t s) = 0;
    virtual void group_begin() = 0;
    virtual void group_end() = 0;
    virtual bool alive() const noexcept = 0;
    virtual void shutdown() noexcept = 0;
    virtual void ctl_send(const void * buf, size_t bytes) = 0;
    virtual void ctl_recv(void * buf, size_t bytes) = 0;
    virtual void ctl_all_gather(const void * mine, void * all, size_t bytes) = 0;
    virtual int local_ranks() const = 0;
    virtual int local_downstream() const = 0;
};
}  // namespace tqllm
