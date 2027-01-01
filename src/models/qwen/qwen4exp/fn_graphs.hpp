#pragma once
// Flash-Next decode graphs: the part of a decode / verify step before the routing readback is captured each step and
// launched from an exec that is updated in place. Graphs belong to one DecodeModel (a request's sequence), keyed by its
// owner id (decode_rules.hpp next_graph_owner), and are released when the model ends: keyed by the model's address, a
// model built where a finished one had lived inherited its warm-up calls and execs, and every finished model's execs
// stayed (G2). Layers of one kind share an exec (every step updates all kernel parameters, weights included): one exec
// per layer and variant (~11 x 49) held ~1.3 GB the expert banks had taken. A shape keeps a few execs, one per launch in
// flight.
#include "core/graph_lifetime_hooks.hpp"
#include "debug.hpp"
#include "decode_rules.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace tqllm::flashnext {

class DecodeGraphs {
    struct Key { uint64_t owner; int kind, n; size_t nodes; bool operator<(const Key & o) const { return std::tie(owner, kind, n, nodes) < std::tie(o.owner, o.kind, o.n, o.nodes); } };
    struct Slot { cudaGraphExec_t exec = nullptr; cudaEvent_t done = nullptr; };
    GraphWarmup warm_;
    std::map<Key, std::vector<Slot>> pools_;
    // execs of released owners by shape (kind, rows, nodes), at most kExecsPerShape each: a new owner's first capture of a
    // shape updates one in place instead of instantiating (a new conversation's warm-up paid ~13 ms of instantiations)
    std::map<std::tuple<int, int, size_t>, std::vector<Slot>> spare_;
    std::set<uint64_t> disabled_;
    size_t launched_ = 0, instantiated_ = 0;
    static void ck(cudaError_t e) {
        if (e != cudaSuccess) {
            cudaGetLastError();
            throw std::runtime_error(std::string("decode graphs: ") + cudaGetErrorString(e));
        }
    }
    struct GraphGuard {
        cudaGraph_t & cg;
        ~GraphGuard() { if (cg) cudaGraphDestroy(cg); }
    };
    void clear_spares() {
        for (auto & [k, v] : spare_) {
            for (auto & g : v) {
                if (g.done) { cudaEventSynchronize(g.done); cudaEventDestroy(g.done); }
                if (g.exec) tqllm::graph_exec_destroy(g.exec);
            }
        }
        spare_.clear();
    }
public:
    static constexpr size_t kExecsPerShape = 8;
    int fail_instantiate_for_test = 0;
    // calls 1-2 of each (owner, layer, rows) run plain, later ones are captured (GraphWarmup)
    bool capture(uint64_t owner, int layer, int n, bool plain, int warmup = 2) {
        if (disabled_.count(owner)) return false;
        return warm_.capture(owner, layer, n, plain, warmup);
    }
    void disable(uint64_t owner) {
        disabled_.insert(owner);
        warm_.forget(owner);
        clear_spares();
    }
    void reset_warmup() { warm_.clear(); }  // lazy scratch was released (a prefill): every key runs plain twice again
    bool is_disabled(uint64_t owner) const { return disabled_.count(owner) != 0; }
    bool try_launch(uint64_t owner, int kind, int n, cudaGraph_t cg, cudaStream_t stream) {
        GraphGuard cg_guard{cg};
        if (disabled_.count(owner)) return false;
        size_t nodes = 0;
        if (const cudaError_t e = cudaGraphGetNodes(cg, nullptr, &nodes); e != cudaSuccess) {
            cudaGetLastError();
            if (e == cudaErrorMemoryAllocation) disable(owner);
            return false;
        }
        auto & pool = pools_[Key{owner, kind, n, nodes}];
        Slot * slot = nullptr;
        bool added_to_pool = false;
        for (auto & g : pool) if (cudaEventQuery(g.done) == cudaSuccess) { slot = &g; break; }
        if (!slot && pool.size() < kExecsPerShape) {
            auto sp = spare_.find({kind, n, nodes});
            if (sp != spare_.end() && !sp->second.empty()) {
                pool.push_back(sp->second.back());
                sp->second.pop_back();
                slot = &pool.back();
                added_to_pool = true;
            } else {
                Slot fresh{};
                if (const cudaError_t e = cudaEventCreateWithFlags(&fresh.done, cudaEventDisableTiming); e != cudaSuccess) {
                    cudaGetLastError();
                    if (e == cudaErrorMemoryAllocation) disable(owner);
                    return false;
                }
                pool.push_back(fresh);
                slot = &pool.back();
                added_to_pool = true;
            }
        }
        if (!slot) {
            slot = &pool.front();
            if (const cudaError_t e = cudaEventSynchronize(slot->done); e != cudaSuccess) {
                cudaGetLastError();
                if (e == cudaErrorMemoryAllocation) disable(owner);
                return false;
            }
        }
        auto rollback_new_slot = [&] {
            if (!added_to_pool || pool.empty()) return;
            Slot & back = pool.back();
            if (back.exec) tqllm::graph_exec_destroy(back.exec);
            if (back.done) cudaEventDestroy(back.done);
            pool.pop_back();
        };
        if (slot->exec) {
            cudaGraphExecUpdateResultInfo info;
            if (tqllm::graph_exec_update(slot->exec, cg, &info) != cudaSuccess) {
                cudaGetLastError();
                tqllm::graph_exec_destroy(slot->exec);
                slot->exec = nullptr;
            }
        }
        if (!slot->exec) {
            cudaError_t ie = cudaSuccess;
            if (fail_instantiate_for_test > 0) {
                --fail_instantiate_for_test;
                void * tmp = nullptr;
                ie = cudaMalloc(&tmp, size_t(1) << 44);
                if (ie == cudaSuccess && tmp) { cudaFree(tmp); ie = cudaErrorMemoryAllocation; }
            } else {
                ie = tqllm::graph_exec_instantiate(&slot->exec, cg, 0);
            }
            if (ie != cudaSuccess) {
                cudaGetLastError();
                slot->exec = nullptr;
                rollback_new_slot();
                if (ie == cudaErrorMemoryAllocation) disable(owner);
                return false;
            }
            ++instantiated_;
        }
        cudaGraphDestroy(cg);
        cg = nullptr;
        // TQLLM_DEBUG=graphs: launches and instantiations (an exec that cannot be updated in place is built again)
        static const bool log = tqllm::debug_on("graphs");
        if (log && ++launched_ % 4096 == 0)
            std::fprintf(stderr, "tqllm: decode graphs: %zu launches, %zu instantiated, %zu execs\n", launched_, instantiated_, execs());
        if (const cudaError_t le = cudaGraphLaunch(slot->exec, stream); le != cudaSuccess) {
            cudaGetLastError();
            if (le == cudaErrorMemoryAllocation) disable(owner);
            return false;
        }
        if (const cudaError_t re = cudaEventRecord(slot->done, stream); re != cudaSuccess) {
            cudaGetLastError();
        }
        return true;
    }
    // launches the captured graph cg (taken) on `stream` from an exec of this owner and shape that is not in flight
    void launch(uint64_t owner, int kind, int n, cudaGraph_t cg, cudaStream_t stream) {
        if (!try_launch(owner, kind, n, cg, stream))
            throw std::runtime_error("decode graphs: out of memory");
    }
    // a finished model: its warm-up counts go, its execs become spares of their shape up to kExecsPerShape (the rest are
    // destroyed; a launch still queued finishes first). The spares are bounded by the shapes, not by the owners (G2).
    void release(uint64_t owner) {
        disabled_.erase(owner);
        warm_.forget(owner);
        for (auto it = pools_.lower_bound(Key{owner, -(1 << 30), -(1 << 30), 0}); it != pools_.end() && it->first.owner == owner;) {
            auto & spares = spare_[{it->first.kind, it->first.n, it->first.nodes}];
            for (auto & g : it->second) {
                if (g.done) cudaEventSynchronize(g.done);
                if (g.exec && g.done && spares.size() < kExecsPerShape) { spares.push_back(g); continue; }
                if (g.done) cudaEventDestroy(g.done);
                if (g.exec) tqllm::graph_exec_destroy(g.exec);
            }
            it = pools_.erase(it);
        }
    }
    size_t execs() const { size_t k = 0; for (const auto & [key, pool] : pools_) for (const auto & g : pool) k += g.exec != nullptr; return k; }
    size_t spare_execs() const { size_t k = 0; for (const auto & [key, v] : spare_) k += v.size(); return k; }
    size_t warm_entries() const { return warm_.size(); }
    size_t instantiated() const { return instantiated_; }
};

}  // namespace tqllm::flashnext
