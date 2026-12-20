// HostExpertTier lifecycle, Linux 2 MiB THP chunk allocation, CPU-lane calibration, and
// cross-rank elastic rebalancing for NemoChonk.
#include "nemochonk_cuda_impl.hpp"

#include "device_free.hpp"
#include "device_free_cuda.hpp"
#include "host_expert_tier_plan.hpp"
#include "tp_comm.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace tqllm {

namespace {

bool host_tier_high_cap(size_t model_experts_b, size_t model_total_b) noexcept {
    return nemochonk_host_tier_high_cap(uint64_t(model_experts_b), uint64_t(model_total_b), uint64_t(host_ram_bytes()));
}

bool nemochonk_linux_thp_sync_defrag() noexcept {
#if defined(__linux__)
    static const bool sync_defrag = []() noexcept -> bool {
        try {
            std::ifstream f("/sys/kernel/mm/transparent_hugepage/defrag");
            std::string s;
            if (!f || !std::getline(f, s)) return false;
            return s.find("[madvise]") != std::string::npos || s.find("[always]") != std::string::npos;
        } catch (...) {
            return false;
        }
    }();
    return sync_defrag;
#else
    return false;
#endif
}

}  // namespace

void * nemochonk_mmap_host_chunk(size_t bytes, bool align_2m, size_t & mapped_bytes) noexcept {
    mapped_bytes = 0;
#if defined(__linux__)
    constexpr size_t kThpAlign = size_t(2) << 20;
    const long raw_ps = sysconf(_SC_PAGESIZE);
    const size_t page_sz = (raw_ps > 0) ? size_t(raw_ps) : size_t(4096);
    const size_t align = align_2m ? std::max(kThpAlign, page_sz) : page_sz;
    if (bytes == 0 || bytes > std::numeric_limits<size_t>::max() - (2u * align)) return nullptr;
    const size_t aligned_b = (bytes + align - 1u) & ~(align - 1u);
    void * raw = mmap(nullptr, aligned_b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return nullptr;
    if (!align_2m || (reinterpret_cast<uintptr_t>(raw) & (align - 1u)) == 0) {
        mapped_bytes = aligned_b;
        return raw;
    }
    (void) munmap(raw, aligned_b);
    const size_t total = aligned_b + align;
    raw = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return nullptr;
    const uintptr_t base = reinterpret_cast<uintptr_t>(raw);
    const uintptr_t aligned = (base + align - 1u) & ~(align - 1u);
    const size_t head = size_t(aligned - base);
    const size_t tail = align - head;
    if (head > 0) (void) munmap(raw, head);
    if (tail > 0) (void) munmap(reinterpret_cast<void *>(aligned + aligned_b), tail);
    mapped_bytes = aligned_b;
    return reinterpret_cast<void *>(aligned);
#else
    (void) bytes;
    (void) align_2m;
    return nullptr;
#endif
}

void nemochonk_munmap_host_chunk(void * ptr, size_t mapped_bytes) noexcept {
#if defined(__linux__)
    if (ptr && mapped_bytes > 0) (void) munmap(ptr, mapped_bytes);
#else
    (void) ptr;
    (void) mapped_bytes;
#endif
}

bool nemochonk_linux_thp_available() noexcept {
#if defined(__linux__)
    static const bool enabled = []() noexcept -> bool {
        try {
            std::ifstream f("/sys/kernel/mm/transparent_hugepage/enabled");
            std::string s;
            if (!f || !std::getline(f, s)) return false;
            return s.find("[never]") == std::string::npos;
        } catch (...) {
            return false;
        }
    }();
    return enabled;
#else
    return false;
#endif
}

char * NemoChonkCuda::alloc_host_tier_chunk(int chunk_idx, size_t bytes, bool allow_thp) noexcept {
    if (chunk_idx < 0 || bytes == 0) return nullptr;
    if (size_t(chunk_idx) >= host_tier_chunk_mmap_bytes.size()) {
        try { host_tier_chunk_mmap_bytes.resize(size_t(chunk_idx) + 1u, 0u); } catch (...) { return nullptr; }
    }
    host_tier_chunk_mmap_bytes[size_t(chunk_idx)] = 0u;
#if defined(__linux__)
    constexpr size_t kThpAlign = size_t(2) << 20;
    // Request 2 MiB THP while unfragmented RAM remains (>= reserve + bytes + 4 GiB) on hosts > 32 GiB
    // so both ranks get ~100% 2 MiB huge pages without triggering synchronous compaction or OS swap.
    bool want_thp = false;
    if (allow_thp && nemochonk_linux_thp_available() && bytes >= kThpAlign && host_ram_bytes() > (size_t(32) << 30)) {
        try {
            size_t min_avail = host_tier_reserve_b + bytes + (size_t(4) << 30);
            if (nemochonk_linux_thp_sync_defrag()) {
                // Under synchronous THP compaction ([madvise]/[always]), switch to 4 KiB pages once >50% of
                // host RAM is pinned with unmovable CUDA pages so direct reclaim never pushes anonymous RAM to swap.
                min_avail = std::max(min_avail, host_ram_bytes() / 2u);
            }
            want_thp = host_available_ram_bytes() >= min_avail;
        } catch (...) {
            want_thp = false;
        }
    }
    // Always back Linux HostTier chunks with anonymous mmap + cudaHostRegister (2 MiB THP when eligible,
    // plain 4 KiB pages otherwise) so free_host_tier_chunk() returns physical RAM synchronously to Linux
    // via munmap() instead of retaining freed chunks inside glibc's heap under tqserve's 1 GiB mallopt.
    size_t mapped_b = 0;
    if (void * p = nemochonk_mmap_host_chunk(bytes, want_thp, mapped_b); p && mapped_b > 0) {
        if (want_thp) {
            (void) madvise(p, mapped_b, MADV_HUGEPAGE);
            // Fault 1 byte per 2 MiB stride so Linux backs the VMA with 2 MiB THP before CUDA pins it.
            auto * cp = static_cast<volatile char *>(p);
            for (size_t off = 0; off < mapped_b; off += kThpAlign) cp[off] = 0;
        }
        if (cudaHostRegister(p, mapped_b, cudaHostRegisterPortable) == cudaSuccess) {
            host_tier_chunk_mmap_bytes[size_t(chunk_idx)] = mapped_b;
            return static_cast<char *>(p);
        }
        (void) cudaGetLastError();
        nemochonk_munmap_host_chunk(p, mapped_b);
    }
#else
    (void) allow_thp;
#endif
    char * m = nullptr;
    if (cudaMallocHost(reinterpret_cast<void **>(&m), bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    return m;
}

void NemoChonkCuda::free_host_tier_chunk(int chunk_idx, char * ptr) noexcept {
    if (!ptr) return;
    const size_t mapped_b =
        (chunk_idx >= 0 && size_t(chunk_idx) < host_tier_chunk_mmap_bytes.size())
            ? host_tier_chunk_mmap_bytes[size_t(chunk_idx)]
            : 0u;
    if (mapped_b > 0) {
        host_tier_chunk_mmap_bytes[size_t(chunk_idx)] = 0u;
        (void) cudaHostUnregister(ptr);
        (void) cudaGetLastError();
        nemochonk_munmap_host_chunk(ptr, mapped_b);
    } else {
        (void) cudaFreeHost(ptr);
        (void) cudaGetLastError();
    }
}

int NemoChonkCuda::attach_host_tier_chunks(int max_add, size_t ram_floor, size_t vram_floor, bool allow_thp) {
    if (!host_tier || max_add <= 0) return 0;
    const size_t chunk_b = host_tier->chunk_bytes();
    int added = 0;
    for (int k = 0; k < host_tier->chunks() && added < max_add; ++k) {
        if (host_tier->attached(k)) continue;
        if (host_available_ram_bytes() < ram_floor + chunk_b) break;
        if (vram_floor > 0 && device_free_bytes() <= vram_floor) break;
        char * m = alloc_host_tier_chunk(k, chunk_b, allow_thp);
        if (!m) break;
        try {
            host_tier->attach(k, m);
        } catch (...) {
            free_host_tier_chunk(k, m);
            throw;
        }
        ++added;
    }
    return added;
}

void NemoChonkCuda::calibrate_cpu_lane_once() {
    if (cpu_lane_calibrated || (!cpu_exec && !host_tier)) return;
    cpu_lane_calibrated = true;
    const NemoChonkScopedDevice dev_guard(owner_dev);

    // 1) Measure actual pinned-host -> device PCIe H2D link speed (~15 ms on discrete GPUs).
    cudaStream_t ps = bank_miss_stream ? bank_miss_stream : (miss_stream ? miss_stream.get() : s());
    pcie_h2d_gbps = measure_pcie_h2d_gbps(ps);

    if (!cpu_exec) return;

    struct CalParkGuard {
        HostTierCpuExec * exec;
        ~CalParkGuard() noexcept {
            if (exec) exec->park();
        }
    } park_guard{cpu_exec.get()};

    // 2) Measure sustained host DDR streaming read bandwidth (~5 ms).
    host_ddr_gbps = cpu_exec->measure_ddr_gbps();

    // 3) Cold-RAM per-class CPU kernel calibration (~10 ms/class).
    using CalKey = std::tuple<uint32_t, uint32_t, uint32_t, uint8_t, uint8_t, uint32_t,
                              size_t, size_t, size_t, size_t, size_t, size_t>;
    std::map<CalKey, HostTierCpuTiming> cal_cache;
    double cpu_bw_sum = 0.0;
    int cpu_bw_n = 0;
    int eligible_n = 0;
    for (int mi = 0; mi < n_local_moe; ++mi) {
        if (size_t(mi) >= moe_cpu_eligible.size() || !moe_cpu_eligible[size_t(mi)]) continue;
        ++eligible_n;
        const auto & d = moe_cpu_desc[size_t(mi)];
        uint32_t clamp_bits = 0;
        std::memcpy(&clamp_bits, &d.relu_clamp, sizeof(clamp_bits));
        const CalKey key{d.gate_type, d.up_type, d.down_type, uint8_t(d.activation), uint8_t(d.down_col_major),
                         clamp_bits, d.piece[0], d.piece[1], d.piece[2], d.piece[3], d.piece[4], d.piece[5]};
        auto it = cal_cache.find(key);
        if (it == cal_cache.end()) {
            it = cal_cache.emplace(key, cpu_exec->calibrate(d)).first;
        }
        moe_cpu_cost[size_t(mi)] = it->second;
        if (it->second.valid() && size_t(mi) < moe_slot_bytes.size() && moe_slot_bytes[size_t(mi)] > 0) {
            cpu_bw_sum += double(moe_slot_bytes[size_t(mi)]) / (it->second.estimate_ms(1) * 1.0e6);
            ++cpu_bw_n;
        }
    }
    const double avg_cpu_gbps = cpu_bw_n > 0 ? (cpu_bw_sum / double(cpu_bw_n)) : 0.0;
    const size_t scr_b = (bank && bank->transient_scratch_slots() > 0 && max_moe_slot_bytes > 0)
                             ? (max_moe_slot_bytes * size_t(bank->transient_scratch_slots()))
                             : 0u;
    std::fprintf(stderr,
                 "nemochonk: blocks %d..%d, host-tier CPU lane calibrated (%d/%d MoE, %d threads, %.1f MiB GPU scratch, %.1f GB/s PCIe, %.1f GB/s DDR, %.1f GB/s CPU)\n",
                 lo, hi - 1, eligible_n, n_local_moe, cpu_exec->threads(),
                 double(scr_b) / double(size_t(1) << 20), pcie_h2d_gbps, host_ddr_gbps, avg_cpu_gbps);
}

void NemoChonkCuda::detach_host_tier_from_bank(const char * what) {
    if (!drain_streams()) {
        throw std::runtime_error(std::string("nemochonk: CUDA stream drain failed ") + what);
    }
    if (host_tier_enabled_in_bank) {
        // Clear policy flags before calling set_host_tier(nullptr) because MixedExpertCache resets
        // s.tier = nullptr even if cudaStreamSynchronize() fails and throws.
        host_tier_enabled_in_bank = false;
        host_tier_partial_ram = false;
        host_tier_scan_bypass = false;
        host_tier_copy_back = false;
        host_tier_discard_pages->store(false, std::memory_order_relaxed);
        bank->set_host_tier(nullptr);
    }
    nemochonk_check(cudaDeviceSynchronize(), what);
    host_tier->complete(host_tier->mark() + 1);
    sw_cache.release();
}

bool NemoChonkCuda::apply_host_tier_bank_policy(int attached, int before) {
    const size_t chunk_b = host_tier->chunk_bytes();
    const int min_blocks = std::max(cfg.n_expert_used * 2, 32);
    bool class_ok = attached >= host_tier_min_viable_chunks;
    for (const auto & lw : local) {
        if (!lw.has_moe || lw.float_experts[0].p) continue;
        if (!host_tier->has_layer(lw.moe_idx) || host_tier->class_active_blocks(lw.moe_idx) < min_blocks) {
            class_ok = false;
            break;
        }
    }
    if (class_ok && mtp.loaded && mtp.layer.has_moe && !mtp.layer.float_experts[0].p) {
        if (!host_tier->has_layer(mtp.layer.moe_idx) || host_tier->class_active_blocks(mtp.layer.moe_idx) < min_blocks) {
            class_ok = false;
        }
    }
    if (!class_ok) {
        for (int k = host_tier->chunks() - 1; k >= 0; --k) {
            if (host_tier->attached(k)) free_host_tier_chunk(k, host_tier->detach(k));
        }
        host_tier_partial_ram = false;
        host_tier_scan_bypass = false;
        host_tier_copy_back = false;
        host_tier_discard_pages->store(false, std::memory_order_relaxed);
        if (before > 0) {
            std::fprintf(stderr, "nemochonk: blocks %d..%d, pinned host expert tier detached under RAM pressure\n",
                         lo, hi - 1);
        }
        return false;
    }

    const size_t attached_bytes = size_t(attached) * chunk_b;
    const bool disjoint_cb = host_tier_disjoint_copy_back(attached_bytes, host_tier_total_experts_b, host_tier_vram_bank_b);
    const bool cb = disjoint_cb || host_tier_needs_copy_back(attached_bytes, host_tier_total_experts_b, host_tier_vram_bank_b);
    const bool true_partial_ram = tqllm::host_tier_partial_ram(attached_bytes, host_tier_total_experts_b,
                                                               cb ? host_tier_vram_bank_b : 0u);
    const bool partial_ram = disjoint_cb || true_partial_ram;
    const bool high_ht_cap = host_tier_high_cap(host_tier_model_experts_b, host_tier_model_total_b);
    const bool discard_pages = host_tier_should_discard_pages(
        partial_ram, attached_bytes, host_tier_total_experts_b,
        host_tier_model_experts_b, host_ram_bytes(), high_ht_cap);

    // Commit tier + bank state BEFORE exposing policy flags so a throw never leaves stale flags active.
    host_tier->set_frequency_admission(true_partial_ram);
    bank->set_host_tier(host_tier.get(), /*prefetch=*/false, /*copy_back=*/cb,
                        /*scan_bypass=*/true_partial_ram, /*decode_exclusive=*/true_partial_ram && !cb);
    host_tier_partial_ram = partial_ram;
    host_tier_scan_bypass = true_partial_ram;
    host_tier_copy_back = cb;
    host_tier_discard_pages->store(discard_pages, std::memory_order_relaxed);
    host_tier_enabled_in_bank = true;
    return true;
}

void NemoChonkCuda::fit_host_tier() {
    if (!host_tier || !bank || host_tier->chunks() <= 0 || host_tier_min_viable_chunks > host_tier->chunks()) return;
    const NemoChonkScopedDevice dev_guard(owner_dev);
    const size_t chunk_b = host_tier->chunk_bytes();
    const size_t local_ranks = size_t(std::max(1, tp ? tp->local_ranks() : 1));
    const int before = host_tier->attached_chunks();
    const int max_target = (host_tier_target_chunks > 0)
                               ? std::min(host_tier->chunks(), host_tier_target_chunks)
                               : host_tier->chunks();
    const size_t cur_avail = host_available_ram_bytes();
    const bool want_detach = before > 0 && cur_avail < host_tier_reserve_b;
    // Leave per-rank headroom plus downstream ranks' minimum viable chunk floor on initial fit (preventing
    // rank-0-first THP attachment from starving downstream ranks on tight-RAM hosts), and 1 chunk of
    // hysteresis on later re-attaches so drain_idle never oscillates.
    const size_t rem_downstream = (local_ranks > 1u && tp && tp->rank() + 1 < tp->world())
                                      ? size_t(tp->world() - 1 - tp->rank())
                                      : 0u;
    const size_t downstream_floor_b = rem_downstream * size_t(std::max(0, host_tier_min_viable_chunks)) * chunk_b;
    const size_t attach_reserve = host_tier_fitted_once
        ? (host_tier_reserve_b + chunk_b)
        : (host_tier_reserve_b + (local_ranks > 1u ? local_ranks * chunk_b : size_t(0)) + downstream_floor_b);
    const int target_add = !want_detach
        ? host_tier_attach_chunks(before, max_target, host_tier_min_viable_chunks,
                                  uint64_t(cur_avail), uint64_t(attach_reserve), uint64_t(chunk_b),
                                  !host_tier_fitted_once, int(local_ranks))
        : 0;
    const bool first_fit = !host_tier_fitted_once;
    const bool want_attach = target_add > 0;
    host_tier_fitted_once = true;
    if (!want_detach && !want_attach) return;

    try {
        detach_host_tier_from_bank("before fitting host expert tier");

        if (want_detach) {
            const size_t target = host_tier_reserve_b + chunk_b;
            for (int k = host_tier->chunks() - 1; k >= 0 && host_available_ram_bytes() < target; --k) {
                if (host_tier->attached(k)) free_host_tier_chunk(k, host_tier->detach(k));
            }
        } else {
            // Reclaim clean GGUF page cache left over from load_weights() before faulting GiBs of 2 MiB THP
            // chunks so Linux allocates contiguous hugepages immediately without synchronous compaction or swap.
            const bool high_ht_cap = host_tier_high_cap(host_tier_model_experts_b, host_tier_model_total_b);
            if (first_fit && high_ht_cap) {
                for (const auto & m : maps) {
                    if (m) (void) m->discard_pages();
                }
            }
            // Calibrate PCIe/DDR/CPU before pinning GiBs of host RAM to avoid page-compaction jitter.
            calibrate_cpu_lane_once();
            (void) attach_host_tier_chunks(target_add, attach_reserve, /*vram_floor=*/0, /*allow_thp=*/true);
        }

        const int attached = host_tier->attached_chunks();
        if (!apply_host_tier_bank_policy(attached, before)) return;
        const size_t attached_bytes = size_t(attached) * chunk_b;
        if (attached != before) {
            std::fprintf(stderr, "nemochonk: blocks %d..%d, pinned host expert tier %d/%d chunks (%d blocks, %.2f GiB%s)\n",
                         lo, hi - 1, attached, max_target, host_tier->blocks(),
                         double(attached_bytes) / double(size_t(1) << 30),
                         host_tier_copy_back ? ", copy-back" : (host_tier_partial_ram ? ", partial-RAM" : ""));
        }
    } catch (...) {
        fail();
        throw;
    }
}

void NemoChonkCuda::rebalance_host_tier_across_ranks() {
    if (!tp || tp->world() <= 1 || tp->local_ranks() != tp->world()) return;
    const int max_steps = std::max(4, tp->world() * 2);
    if (host_tier_rebalance_steps >= max_steps) return;
    // Skip one post-rebalance request to let donor & receiver caches warm up before measuring misses again,
    // preventing donor cold-start eviction spikes from triggering false reverse shifts.
    if (host_tier_rebalance_cooldown > 0) {
        --host_tier_rebalance_cooldown;
        decode_disk_misses = 0;
        return;
    }
    const NemoChonkScopedDevice dev_guard(owner_dev);
    const bool has_tier = (host_tier && bank && host_tier_enabled_in_bank && host_tier->attached_chunks() > 0);
    // Page-table VRAM for +12 host chunks (~6 GiB) is only ~24 MiB; guard >= 448 MiB decode reserve +
    // lazy pads + 64 MiB headroom (nemochonk_plan_host_tier_rebalance adds kVramPtSpare = 64 MiB to vram_keep).
    const size_t rebal_vram_keep =
        kNemoChonkMinDecodeReserve + remaining_lazy_vram_pad() + unbuilt_floor_bytes();
    const size_t rebal_vram_floor = rebal_vram_keep + (size_t(64) << 20);
    // Sample available host RAM before the barrier so donor munmap cannot inflate the receiver's floor.
    const size_t pre_avail = host_available_ram_bytes();
    NemoChonkRebalanceRank mine{};
    mine.attached = has_tier ? int32_t(host_tier->attached_chunks()) : 0;
    mine.max_chunks = has_tier ? int32_t(host_tier->chunks()) : 0;
    mine.min_viable = has_tier ? int32_t(host_tier_min_viable_chunks) : 0;
    mine.decode_misses = decode_disk_misses;
    mine.chunk_bytes = has_tier ? uint64_t(host_tier->chunk_bytes()) : 0u;
    mine.vram_free = uint64_t(device_free_bytes());
    mine.vram_keep = uint64_t(rebal_vram_keep);

    std::vector<NemoChonkRebalanceRank> all(size_t(tp->world()));
    tp->ctl_all_gather(&mine, all.data(), sizeof(mine));
    if (!tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank");

    const std::vector<int> deltas = nemochonk_plan_host_tier_rebalance(
        all, nemochonk_rebalance_max_shift(host_tier_rebalance_steps));
    const bool any_shift = std::any_of(deltas.begin(), deltas.end(), [](int d) { return d != 0; });
    if (!any_shift) {
        // Decay steady-state miss counters once a large balanced window accumulates so later workload shifts
        // are not drowned out by unbounded historical counts.
        uint64_t tot_m = 0;
        for (const auto & r : all) {
            tot_m = (r.decode_misses > std::numeric_limits<uint64_t>::max() - tot_m)
                        ? std::numeric_limits<uint64_t>::max()
                        : (tot_m + r.decode_misses);
        }
        if (tot_m >= 2000u) decode_disk_misses >>= 1;
        return;
    }

    const int my_delta = deltas[size_t(tp->rank())];
    const size_t rebal_ram_floor = std::min(host_tier_reserve_b, pre_avail);

    // Phase 1: donor rank detaches chunks and frees pinned RAM BEFORE receiver allocates.
    uint64_t freed_bytes = 0;
    int donor_before = 0;
    if (my_delta < 0) {
        donor_before = host_tier->attached_chunks();
        const size_t chunk_b = host_tier->chunk_bytes();
        detach_host_tier_from_bank("during host-tier rebalance (donor)");
        int detached = 0;
        for (int k = host_tier->chunks() - 1; k >= 0 && detached < -my_delta; --k) {
            if (!host_tier->attached(k)) continue;
            free_host_tier_chunk(k, host_tier->detach(k));
            freed_bytes += uint64_t(chunk_b);
            ++detached;
        }
        const int attached = host_tier->attached_chunks();
        (void) apply_host_tier_bank_policy(attached, donor_before);
        host_tier_target_chunks = host_tier->attached_chunks();
    }

    // Barrier 1: confirm exact bytes freed by donor before receiver pins them.
    std::vector<uint64_t> all_freed(size_t(tp->world()), 0);
    tp->ctl_all_gather(&freed_bytes, all_freed.data(), sizeof(freed_bytes));
    if (!tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank");
    uint64_t total_freed = 0;
    for (uint64_t b : all_freed) total_freed += b;

    // Phase 2: receiver rank pins up to the freed byte budget (skip THP mid-serving to avoid compaction stalls).
    uint64_t pinned_bytes = 0;
    if (my_delta > 0 && total_freed >= host_tier->chunk_bytes()) {
        const int before = host_tier->attached_chunks();
        const size_t chunk_b = host_tier->chunk_bytes();
        const int can_add = std::min(my_delta, int(total_freed / chunk_b));
        if (can_add > 0 &&
            host_available_ram_bytes() >= rebal_ram_floor + chunk_b &&
            device_free_bytes() > rebal_vram_floor) {
            detach_host_tier_from_bank("during host-tier rebalance (receiver)");
            const int added = attach_host_tier_chunks(can_add, rebal_ram_floor, rebal_vram_floor, /*allow_thp=*/false);
            const int attached = host_tier->attached_chunks();
            const bool policy_ok = apply_host_tier_bank_policy(attached, before);
            pinned_bytes = policy_ok ? (uint64_t(added) * uint64_t(chunk_b)) : 0u;
            if (policy_ok && added > 0) {
                std::fprintf(stderr,
                             "nemochonk: blocks %d..%d, host-tier rebalance receiver %d -> %d chunks (+%.2f GiB; misses=%llu)\n",
                             lo, hi - 1, before, attached, double(pinned_bytes) / double(size_t(1) << 30),
                             static_cast<unsigned long long>(mine.decode_misses));
            }
            host_tier_target_chunks = std::max(host_tier_target_chunks, host_tier->attached_chunks());
        }
    }

    // Barrier 2: report exact bytes pinned by receiver so donor reclaims any unpinned remainder (zero net loss).
    std::vector<uint64_t> all_pinned(size_t(tp->world()), 0);
    tp->ctl_all_gather(&pinned_bytes, all_pinned.data(), sizeof(pinned_bytes));
    if (!tp->alive()) throw std::runtime_error("nemochonk: layer split lost a peer rank");
    uint64_t total_pinned = 0;
    for (uint64_t b : all_pinned) total_pinned += b;

    if (my_delta < 0 && freed_bytes > 0) {
        const size_t chunk_b = host_tier->chunk_bytes();
        const uint64_t unpinned = freed_bytes > total_pinned ? (freed_bytes - total_pinned) : 0u;
        const int reclaim = int(unpinned / chunk_b);
        if (reclaim > 0 && host_available_ram_bytes() >= rebal_ram_floor + chunk_b) {
            const int cur_before = host_tier->attached_chunks();
            detach_host_tier_from_bank("during host-tier rebalance (donor reclaim)");
            (void) attach_host_tier_chunks(reclaim, rebal_ram_floor, /*vram_floor=*/0, /*allow_thp=*/false);
            const int attached = host_tier->attached_chunks();
            (void) apply_host_tier_bank_policy(attached, cur_before);
            host_tier_target_chunks = host_tier->attached_chunks();
        }
        const int final_attached = host_tier->attached_chunks();
        if (final_attached < donor_before) {
            std::fprintf(stderr,
                         "nemochonk: blocks %d..%d, host-tier rebalance donor %d -> %d chunks (-%.2f GiB; misses=%llu)\n",
                         lo, hi - 1, donor_before, final_attached,
                         double(size_t(donor_before - final_attached) * chunk_b) / double(size_t(1) << 30),
                         static_cast<unsigned long long>(mine.decode_misses));
        }
    }

    // Lockstep across all ranks so the step counter, cooldown, and miss window stay identical cluster-wide.
    decode_disk_misses = 0;
    if (total_pinned > 0) ++host_tier_rebalance_steps;
    host_tier_rebalance_cooldown = 2;
}

}  // namespace tqllm
