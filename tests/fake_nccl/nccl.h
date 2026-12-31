#pragma once
// Minimal fake NCCL header for tests/tp_comm_abort.cpp.
// Simulates NCCL's collective commDestroySync barrier (ncclCommDestroy blocks until all ranks enter it or the
// test's safety watchdog cancels it), immediate ncclCommAbort, and an optional blocking collective hook that
// waits until ncclCommAbort fires (or the watchdog cancels it).
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

using ncclResult_t = int;
using ncclDataType_t = int;
using ncclRedOp_t = int;

inline constexpr ncclResult_t ncclSuccess = 0;
inline constexpr ncclResult_t ncclInternalError = 1;
inline constexpr ncclDataType_t ncclFloat = 0;
inline constexpr ncclDataType_t ncclUint8 = 1;
inline constexpr ncclRedOp_t ncclSum = 0;

struct ncclUniqueId {
    char internal[128];
};

struct ncclComm;
using ncclComm_t = ncclComm *;

namespace tqllm_fake_nccl {

struct Group {
    int world = 0;
    std::mutex mu;
    std::condition_variable cv;
    int destroyed = 0;
    int aborted_ranks = 0;
    bool aborted = false;
    bool cancelled = false;
    bool collective_entered = false;
};

struct CommRecord {
    std::shared_ptr<Group> group;
    int rank = 0;
    std::atomic<int> aborts{0};
    std::atomic<int> destroys{0};
};

struct State {
    std::mutex mu;
    uint64_t next_id = 1;
    std::map<uint64_t, std::shared_ptr<Group>> groups;
    std::vector<std::unique_ptr<CommRecord>> comms;
    std::vector<std::unique_ptr<ncclComm>> handles;
    std::atomic<bool> block_all_reduce_until_abort{false};
    std::atomic<bool> block_abort_until_cancelled{false};
    std::atomic<bool> same_process_reclaim{false};
    std::atomic<bool> all_reduce_entered{false};
    std::atomic<int> abort_calls{0};
    std::atomic<int> abort_exited{0};
    std::atomic<int> destroy_calls{0};
    std::atomic<int> destroy_exited{0};
    std::atomic<int> destroy_timed_out{0};
    std::atomic<int> double_free_or_abort{0};

    void reset() {
        cancel_all();
        std::lock_guard<std::mutex> lk(mu);
        groups.clear();
        handles.clear();
        comms.clear();
        block_all_reduce_until_abort = false;
        block_abort_until_cancelled = false;
        same_process_reclaim = false;
        all_reduce_entered = false;
        abort_calls = 0;
        abort_exited = 0;
        destroy_calls = 0;
        destroy_exited = 0;
        destroy_timed_out = 0;
        double_free_or_abort = 0;
    }

    void cancel_all() {
        std::vector<std::shared_ptr<Group>> snap;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto & kv : groups) snap.push_back(kv.second);
        }
        for (auto & g : snap) {
            {
                std::lock_guard<std::mutex> lk(g->mu);
                g->cancelled = true;
            }
            g->cv.notify_all();
        }
    }
};

inline State & state() {
    static State s;
    return s;
}

}  // namespace tqllm_fake_nccl

struct ncclComm {
    tqllm_fake_nccl::CommRecord * rec = nullptr;
};

inline int ncclGetVersion(int * version) {
    if (!version) return ncclInternalError;
    *version = 22605;
    return ncclSuccess;
}

inline const char * ncclGetErrorString(ncclResult_t result) {
    return result == ncclSuccess ? "no error" : "internal error";
}

inline ncclResult_t ncclGetUniqueId(ncclUniqueId * uniqueId) {
    if (!uniqueId) return ncclInternalError;
    std::memset(uniqueId, 0, sizeof(*uniqueId));
    auto & st = tqllm_fake_nccl::state();
    std::lock_guard<std::mutex> lk(st.mu);
    const uint64_t id = st.next_id++;
    std::memcpy(uniqueId->internal, &id, sizeof(id));
    return ncclSuccess;
}

inline ncclResult_t ncclCommInitRank(ncclComm_t * comm, int nranks, ncclUniqueId commId, int rank) {
    if (!comm || nranks < 1 || rank < 0 || rank >= nranks) return ncclInternalError;
    uint64_t id = 0;
    std::memcpy(&id, commId.internal, sizeof(id));
    auto & st = tqllm_fake_nccl::state();
    std::lock_guard<std::mutex> lk(st.mu);
    auto & g = st.groups[id];
    if (!g) {
        g = std::make_shared<tqllm_fake_nccl::Group>();
        g->world = nranks;
    }
    auto rec = std::make_unique<tqllm_fake_nccl::CommRecord>();
    rec->group = g;
    rec->rank = rank;
    auto handle = std::make_unique<ncclComm>(ncclComm{rec.get()});
    *comm = handle.get();
    st.handles.push_back(std::move(handle));
    st.comms.push_back(std::move(rec));
    return ncclSuccess;
}

inline ncclResult_t ncclCommAbort(ncclComm_t comm) {
    if (!comm || !comm->rec) return ncclInternalError;
    auto & st = tqllm_fake_nccl::state();
    st.abort_calls.fetch_add(1);
    const int prev_a = comm->rec->aborts.fetch_add(1);
    if (prev_a > 0 || comm->rec->destroys.load() > 0) st.double_free_or_abort.fetch_add(1);
    auto g = comm->rec->group;
    bool should_block = st.block_abort_until_cancelled.load();
    {
        std::unique_lock<std::mutex> lk(g->mu);
        g->aborted = true;
        ++g->aborted_ranks;
        if (st.same_process_reclaim.load() && g->destroyed > 0 && g->destroyed + g->aborted_ranks >= g->world) {
            should_block = true;
        }
        g->cv.notify_all();
        if (should_block) {
            g->cv.wait(lk, [&] { return g->cancelled; });
        }
    }
    st.abort_exited.fetch_add(1);
    return ncclSuccess;
}

inline ncclResult_t ncclCommDestroy(ncclComm_t comm) {
    if (!comm || !comm->rec) return ncclInternalError;
    auto & st = tqllm_fake_nccl::state();
    st.destroy_calls.fetch_add(1);
    const int prev_d = comm->rec->destroys.fetch_add(1);
    if (prev_d > 0 || comm->rec->aborts.load() > 0) st.double_free_or_abort.fetch_add(1);
    auto g = comm->rec->group;
    std::unique_lock<std::mutex> lk(g->mu);
    ++g->destroyed;
    g->cv.notify_all();
    if (st.same_process_reclaim.load()) {
        if (g->destroyed + g->aborted_ranks < g->world) {
            st.destroy_exited.fetch_add(1);
            return ncclSuccess;
        }
        if (g->aborted_ranks == 0) {
            st.destroy_exited.fetch_add(1);
            return ncclSuccess;
        }
        // Mixed Destroy + Abort in the same process simulates NCCL 2.32.7 commReclaim deadlock.
        g->cv.wait(lk, [&] { return g->cancelled; });
        st.destroy_timed_out.fetch_add(1);
        st.destroy_exited.fetch_add(1);
        return ncclInternalError;
    }
    g->cv.wait(lk, [&] { return g->destroyed >= g->world || g->cancelled; });
    if (g->destroyed < g->world) {
        st.destroy_timed_out.fetch_add(1);
        st.destroy_exited.fetch_add(1);
        return ncclInternalError;
    }
    st.destroy_exited.fetch_add(1);
    return ncclSuccess;
}

inline ncclResult_t ncclAllReduce(const void *, void *, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t comm, cudaStream_t) {
    auto & st = tqllm_fake_nccl::state();
    if (!st.block_all_reduce_until_abort.load()) return ncclSuccess;
    if (!comm || !comm->rec) return ncclInternalError;
    auto g = comm->rec->group;
    {
        std::lock_guard<std::mutex> lk(g->mu);
        g->collective_entered = true;
        st.all_reduce_entered.store(true);
    }
    g->cv.notify_all();
    std::unique_lock<std::mutex> lk(g->mu);
    g->cv.wait(lk, [&] { return g->aborted || g->cancelled; });
    return ncclInternalError;
}
inline ncclResult_t ncclBroadcast(const void *, void *, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t) {
    return ncclSuccess;
}
inline ncclResult_t ncclAllGather(const void *, void *, size_t, ncclDataType_t, ncclComm_t, cudaStream_t) {
    return ncclSuccess;
}
inline ncclResult_t ncclSend(const void *, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t) {
    return ncclSuccess;
}
inline ncclResult_t ncclRecv(void *, size_t, ncclDataType_t, int, ncclComm_t, cudaStream_t) {
    return ncclSuccess;
}
inline ncclResult_t ncclGroupStart() { return ncclSuccess; }
inline ncclResult_t ncclGroupEnd() { return ncclSuccess; }
