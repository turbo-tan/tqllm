#pragma once
// DeepSeek-V4.1-Flash-1214 pinned host RAM expert tier loader and sizing helper.
// Mirrors Flash-Next's fn_host_tier.hpp: reads repacked/tiled experts via pread + POSIX_FADV_DONTNEED so expert
// reads never evict per_layer_token_embd.weight Engram pages from the OS page cache.
#include "deepseek41_arch.hpp"
#include "device_free.hpp"
#include "gguf.hpp"
#include "gguf_mapped.hpp"
#include "host_expert_tier.hpp"
#include "layer_split.hpp"
#include "packed_experts.hpp"
#include "stacked_experts.hpp"
#include "tp_comm.hpp"

#include <cuda_runtime.h>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {

class Ds41TierLoader {
public:
    Ds41TierLoader(const GgufFile & meta, const std::map<std::string, const MappedGguf *> & map_of, int hidden,
                   int expert_ff, bool tile)
        : meta_(meta), map_of_(map_of), hidden_(hidden), expert_ff_(expert_ff), tile_(tile) {}
    ~Ds41TierLoader() {
#ifndef _WIN32
        for (auto & [p, fd] : fds_) ::close(fd);
#endif
    }
    Ds41TierLoader(const Ds41TierLoader &) = delete;
    Ds41TierLoader & operator=(const Ds41TierLoader &) = delete;

    void load(int layer, int expert, char * dst) {
        static const std::array<const char *, 3> suffix{"ffn_gate_exps.weight", "ffn_up_exps.weight",
                                                        "ffn_down_exps.weight"};
        const std::string pfx = "blk." + std::to_string(layer) + ".";
        auto payload = stacked_expert_payload(
            pfx,
            [this](const std::string & n) -> const MappedGguf & {
                const auto & t = meta_.tensors.at(n);
                return *map_of_.at(t.file.empty() ? meta_.path : t.file);
            },
            expert);
#ifndef _WIN32
        std::array<std::vector<char>, 3> raw;
        for (int p = 0; p < 3; ++p) {
            const std::string name = pfx + suffix[size_t(p)];
            const auto & t = meta_.tensors.at(name);
            const auto & mg = *map_of_.at(t.file.empty() ? meta_.path : t.file);
            std::string path;
            uint64_t offset = 0;
            size_t bytes = 0;
            if (!mg.expert_range(name, uint64_t(expert), path, offset, bytes)) continue;
            raw[size_t(p)].resize(bytes);
            const int fd = open_file(path);
            for (size_t done = 0; done < bytes;) {
                const ssize_t r = ::pread(fd, raw[size_t(p)].data() + done, bytes - done, off_t(offset + done));
                if (r <= 0) throw std::runtime_error("deepseek41 host tier: short read of " + path);
                done += size_t(r);
            }
            ::posix_fadvise(fd, off_t(offset), off_t(bytes), POSIX_FADV_DONTNEED);
            payload[size_t(p)].bytes = {raw[size_t(p)].data(), bytes};
        }
#endif
        const auto parts = repack_expert(payload, hidden_, expert_ff_, tile_);
        size_t at = 0;
        for (const auto & part : parts) {
            std::memcpy(dst + at, part.data(), part.size());
            at += part.size();
        }
    }

private:
#ifndef _WIN32
    int open_file(const std::string & path) {
        std::lock_guard<std::mutex> hold(lock_);
        auto it = fds_.find(path);
        if (it != fds_.end()) return it->second;
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("deepseek41 host tier: cannot open " + path);
        fds_.emplace(path, fd);
        return fd;
    }
    std::mutex lock_;
    std::map<std::string, int> fds_;
#endif
    const GgufFile & meta_;
    const std::map<std::string, const MappedGguf *> & map_of_;
    int hidden_ = 0, expert_ff_ = 0;
    bool tile_ = false;
};

struct Ds41HostTierState {
    std::unique_ptr<Ds41TierLoader> loader;
    std::unique_ptr<HostExpertTier> tier;
    char * mem = nullptr;
    size_t bytes = 0;

    void reset() {
        tier.reset();
        if (mem) {
            cudaFreeHost(mem);
            mem = nullptr;
        }
        bytes = 0;
        loader.reset();
    }
};

inline void ds41_init_host_tier(Ds41HostTierState & out, const DeepSeek41Config & cfg, const GgufFile & meta,
                                const std::map<std::string, const MappedGguf *> & map_of, LayerRange lr,
                                const std::vector<size_t> & slot_bytes, size_t total_routed_bytes,
                                size_t host_avail_init, uint32_t verify_cap, bool integrated, bool can_tile,
                                const std::shared_ptr<TpComm> & tp) {
    const char * ht_env = std::getenv("TQLLM_DS41_HOST_TIER_MB");
    const bool ht_explicit_off = (ht_env && std::atoll(ht_env) <= 0);
    const bool ht_explicit_on = (ht_env && std::atoll(ht_env) > 0);
    if (ht_explicit_off || (integrated && !ht_explicit_on)) return;

    size_t owned_all_bytes = 0, max_sb = 0;
    for (uint32_t l = lr.lo; l < lr.hi; ++l) {
        owned_all_bytes += size_t(cfg.expert_count) * slot_bytes[l];
        max_sb = std::max(max_sb, slot_bytes[l]);
    }
    size_t want_bytes = 0;
    if (ht_explicit_on) {
        want_bytes = size_t(std::atoll(ht_env)) << 20;
    } else if (total_routed_bytes > (size_t(64) << 20)) {
        const int l_ranks = tp ? std::max(1, tp->local_ranks()) : 1;
        const size_t kHostReserve = size_t(20) << 30;
        const size_t per_rank = host_avail_init > kHostReserve ? (host_avail_init - kHostReserve) / size_t(l_ranks) : 0;
        want_bytes = std::min(owned_all_bytes, per_rank);
    }
    const size_t min_blocks = std::max<size_t>(64, size_t(cfg.expert_used_count) * verify_cap * 2);
    const size_t min_bytes = max_sb * min_blocks;
    if (max_sb == 0 || want_bytes < min_bytes) return;

    size_t alloc_b = want_bytes;
    while (alloc_b >= min_bytes && cudaMallocHost(reinterpret_cast<void **>(&out.mem), alloc_b) != cudaSuccess) {
        (void)cudaGetLastError();
        alloc_b = (alloc_b / 8) * 7;
    }
    if (!out.mem) return;

    out.bytes = alloc_b;
    out.loader = std::make_unique<Ds41TierLoader>(meta, map_of, int(cfg.embedding_length), int(cfg.expert_ff), can_tile);
    auto * loader = out.loader.get();
    out.tier = std::make_unique<HostExpertTier>(
        int(cfg.block_count), int(cfg.expert_count), slot_bytes, out.mem, out.bytes,
        [loader](int l, int e, char * dst) { loader->load(l, e, dst); }, 8);
    const uint64_t owned_exp = uint64_t(lr.hi - lr.lo) * cfg.expert_count;
    const double pct = owned_exp ? (100.0 * double(out.tier->blocks()) / double(owned_exp)) : 0.0;
    std::fprintf(stderr,
                 "deepseek41: rank %d host expert tier: %.2f GB pinned (%d blocks, %.0f%% of %llu owned experts)\n",
                 tp ? tp->rank() : 0, double(out.bytes) / 1e9, out.tier->blocks(), pct,
                 (unsigned long long)owned_exp);
}

inline std::vector<LayerRange> ds41_agree_split(const DeepSeek41Config & cfg, const GgufFile & meta,
                                                const std::shared_ptr<TpComm> & tp,
                                                const std::vector<uint32_t> & split_at, uint64_t free_b) {
    const uint32_t nl = cfg.block_count;
    if (!tp) return {{0, nl}};
    if (!split_at.empty()) {
        deepseek41_validate_split(cfg, split_ranges(nl, tp->world(), split_at));
    }
    std::vector<uint64_t> cost(nl, 0);
    for (const auto & [name, t] : meta.tensors) {
        if (name.rfind("blk.", 0) != 0) continue;
        const size_t dot = name.find('.', 4);
        if (dot == std::string::npos) continue;
        const unsigned long l = std::strtoul(name.substr(4, dot - 4).c_str(), nullptr, 10);
        if (l < nl) cost[size_t(l)] += t.bytes;
    }
    struct Report { uint64_t free_b, layers; };
    const Report mine{free_b, uint64_t(nl)};
    std::vector<Report> all(size_t(tp->world()));
    tp->ctl_all_gather(&mine, all.data(), sizeof mine);
    std::vector<uint32_t> bounds(size_t(tp->world() - 1), 0);
    if (tp->rank() == 0) {
        std::vector<uint64_t> budgets;
        budgets.reserve(size_t(tp->world()));
        for (int r = 0; r < tp->world(); ++r) {
            if (all[size_t(r)].layers != nl) {
                throw std::runtime_error("deepseek41: --split layer rank " + std::to_string(r) +
                                         " layer count mismatch");
            }
            budgets.push_back(std::max<uint64_t>(1, all[size_t(r)].free_b));
        }
        bounds = split_at.empty() ? deepseek41_choose_split_at(cfg, cost, budgets) : split_at;
        deepseek41_validate_split(cfg, split_ranges(nl, tp->world(), bounds));
        tp->ctl_send(bounds.data(), bounds.size() * sizeof(uint32_t));
    } else {
        tp->ctl_recv(bounds.data(), bounds.size() * sizeof(uint32_t));
    }
    const auto ranges = split_ranges(nl, tp->world(), bounds);
    if (tp->rank() == 0) {
        for (int r = 0; r < tp->world(); ++r) {
            uint64_t c = 0;
            for (uint32_t l = ranges[size_t(r)].lo; l < ranges[size_t(r)].hi; ++l) c += cost[l];
            std::fprintf(stderr, "deepseek41: --split layer rank %d: %.2f GB free, layers %u..%u (%.2f GB)%s\n", r,
                         double(all[size_t(r)].free_b) / 1e9, ranges[size_t(r)].lo, ranges[size_t(r)].hi - 1,
                         double(c) / 1e9, split_at.empty() ? "" : " (--split-at)");
        }
    }
    return ranges;
}

}  // namespace tqllm
