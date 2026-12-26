// HostExpertTier lifecycle, Linux 2 MiB THP chunk allocation, CPU-lane calibration, and
// cross-rank elastic rebalancing for NemoChonk.
#include "nemochonk_cuda_impl.hpp"

#include "auto_drafter.hpp"

#include "device_free.hpp"
#include "device_free_cuda.hpp"
#include "host_expert_tier_plan.hpp"
#include "host_tier_speeds.hpp"
#include "prefill_observer.hpp"
#include "tp_comm.hpp"

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <fcntl.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace tqllm {

namespace {

bool host_tier_high_cap(size_t model_experts_b, size_t model_total_b) noexcept {
    return nemochonk_host_tier_high_cap(uint64_t(model_experts_b), uint64_t(model_total_b), uint64_t(host_ram_bytes()));
}

#if defined(__linux__)
NemoChonkThpDefrag nemochonk_linux_thp_defrag() noexcept {
    static const NemoChonkThpDefrag mode = []() noexcept -> NemoChonkThpDefrag {
        try {
            std::ifstream f("/sys/kernel/mm/transparent_hugepage/defrag");
            std::string s;
            if (!f || !std::getline(f, s)) return NemoChonkThpDefrag::Always;  // fail closed
            return nemochonk_parse_thp_defrag(s);
        } catch (...) {
            return NemoChonkThpDefrag::Always;
        }
    }();
    return mode;
}

uint64_t nemochonk_linux_hpage_pmd_bytes() noexcept {
    static const uint64_t pmd_b = []() noexcept -> uint64_t {
        try {
            std::ifstream f("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size");
            uint64_t v = 0u;
            if (f && (f >> v) && v > 0u) return v;
        } catch (...) {
        }
        return (os::page_size() == 4096u) ? (uint64_t(2) << 20) : 0u;
    }();
    return pmd_b;
}

std::optional<uint64_t> nemochonk_linux_free_thp_bytes(uint64_t thp_bytes) noexcept {
    const int fd = open("/proc/buddyinfo", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return std::nullopt;
    char buf[8192];
    size_t len = 0u;
    std::string overflow;
    for (;;) {
        const ssize_t r = read(fd, buf + len, sizeof(buf) - len);
        if (r < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return std::nullopt;
        }
        if (r == 0) break;
        len += size_t(r);
        if (len == sizeof(buf)) {
            try {
                overflow.append(buf, len);
                len = 0u;
            } catch (...) {
                close(fd);
                return std::nullopt;
            }
        }
    }
    close(fd);
    std::string_view text;
    if (overflow.empty()) {
        text = std::string_view(buf, len);
    } else {
        try {
            if (len > 0u) overflow.append(buf, len);
            text = overflow;
        } catch (...) {
            return std::nullopt;
        }
    }
    return nemochonk_parse_buddyinfo_thp_bytes(text, uint64_t(os::page_size()), thp_bytes);
}
#endif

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

static char * alloc_raw_host_tier_chunk(size_t bytes, size_t reserve_b, bool allow_thp, size_t & out_mapped_b,
                                        size_t avail_hint = 0, size_t total_hint = 0) noexcept {
    out_mapped_b = 0u;
    if (bytes == 0) return nullptr;
#if defined(__linux__)
    constexpr size_t kThpAlign = size_t(2) << 20;
    // Request 2 MiB THP while unfragmented RAM remains (>= reserve + bytes + 4 GiB) on hosts > 32 GiB
    // so both ranks get ~100% 2 MiB huge pages without triggering synchronous compaction or OS swap.
    bool want_thp = false;
    const bool thp_avail = nemochonk_linux_thp_available();
    const NemoChonkThpDefrag defrag_mode = thp_avail ? nemochonk_linux_thp_defrag() : NemoChonkThpDefrag::Async;
    if (allow_thp && thp_avail && bytes >= kThpAlign) {
        try {
            const uint64_t hpage_pmd_b = nemochonk_linux_hpage_pmd_bytes();
            const uint64_t total_b = total_hint ? uint64_t(total_hint) : uint64_t(host_ram_bytes());
            const uint64_t avail_b = avail_hint ? uint64_t(avail_hint) : uint64_t(host_available_ram_bytes());
            if (nemochonk_should_use_thp(bytes, reserve_b, avail_b, total_b,
                                         /*sync_defrag=*/false, std::nullopt, hpage_pmd_b)) {
                const bool sync_defrag = (defrag_mode != NemoChonkThpDefrag::Async);
                if (nemochonk_should_use_thp(bytes, reserve_b, avail_b, total_b,
                                             sync_defrag, std::nullopt, hpage_pmd_b)) {
                    want_thp = true;
                } else {
                    const auto free_thp = nemochonk_linux_free_thp_bytes(hpage_pmd_b);
                    want_thp = nemochonk_should_use_thp(bytes, reserve_b, avail_b, total_b,
                                                        sync_defrag, free_thp, hpage_pmd_b);
                }
            }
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
        } else if (thp_avail && defrag_mode == NemoChonkThpDefrag::Always) {
#ifdef MADV_NOHUGEPAGE
            // Under defrag=[always], un-advised VMAs still trigger direct synchronous compaction on fault;
            // under [madvise]/[defer+madvise], leaving the VMA un-advised lets it take free 2 MiB pages without compacting.
            (void) madvise(p, mapped_b, MADV_NOHUGEPAGE);
#endif
        }
        if (cudaHostRegister(p, mapped_b, cudaHostRegisterPortable) == cudaSuccess) {
            out_mapped_b = mapped_b;
            return static_cast<char *>(p);
        }
        (void) cudaGetLastError();
        nemochonk_munmap_host_chunk(p, mapped_b);
    }
#else
    (void) reserve_b;
    (void) allow_thp;
    (void) avail_hint;
    (void) total_hint;
#endif
    char * m = nullptr;
    if (cudaMallocHost(reinterpret_cast<void **>(&m), bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    return m;
}

static void free_raw_host_tier_chunk(char * ptr, size_t mapped_b) noexcept {
    if (!ptr) return;
#if defined(__linux__)
    if (mapped_b > 0) {
        (void) cudaHostUnregister(ptr);
        (void) cudaGetLastError();
        nemochonk_munmap_host_chunk(ptr, mapped_b);
        return;
    }
#else
    (void) mapped_b;
#endif
    (void) cudaFreeHost(ptr);
    (void) cudaGetLastError();
}

char * NemoChonkCuda::alloc_host_tier_chunk(int chunk_idx, size_t bytes, bool allow_thp,
                                            size_t avail_hint, size_t total_hint) noexcept {
    if (chunk_idx < 0 || bytes == 0) return nullptr;
    if (size_t(chunk_idx) >= host_tier_chunk_mmap_bytes.size()) {
        try { host_tier_chunk_mmap_bytes.resize(size_t(chunk_idx) + 1u, 0u); } catch (...) { return nullptr; }
    }
    host_tier_chunk_mmap_bytes[size_t(chunk_idx)] = 0u;
    size_t mapped_b = 0;
    char * ptr = alloc_raw_host_tier_chunk(bytes, host_tier_reserve_b, allow_thp, mapped_b, avail_hint, total_hint);
    if (ptr && mapped_b > 0) host_tier_chunk_mmap_bytes[size_t(chunk_idx)] = mapped_b;
    return ptr;
}

void NemoChonkCuda::free_host_tier_chunk(int chunk_idx, char * ptr) noexcept {
    if (!ptr) return;
    const size_t mapped_b =
        (chunk_idx >= 0 && size_t(chunk_idx) < host_tier_chunk_mmap_bytes.size())
            ? host_tier_chunk_mmap_bytes[size_t(chunk_idx)]
            : 0u;
    if (mapped_b > 0) host_tier_chunk_mmap_bytes[size_t(chunk_idx)] = 0u;
    free_raw_host_tier_chunk(ptr, mapped_b);
}

int NemoChonkCuda::attach_host_tier_chunks(int max_add, size_t ram_floor, size_t vram_floor, bool allow_thp) {
    if (!host_tier || max_add <= 0) return 0;
    const size_t chunk_b = host_tier->chunk_bytes();
    const size_t total_b = host_ram_bytes();
    int added = 0;
    for (int k = 0; k < host_tier->chunks() && added < max_add; ++k) {
        if (host_tier->attached(k)) continue;
        const size_t avail_b = host_available_ram_bytes();
        if (avail_b < chunk_b || avail_b - chunk_b < ram_floor) break;
        if (vram_floor > 0 && device_free_bytes() <= vram_floor) break;
        char * m = alloc_host_tier_chunk(k, chunk_b, allow_thp, avail_b, total_b);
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
    const auto t_cal0 = std::chrono::steady_clock::now();
    struct CalTimeGuard {
        LoadTimings & lt;
        std::chrono::steady_clock::time_point t0;
        ~CalTimeGuard() noexcept {
            lt.host_tier_init_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
    } cal_timer{load_timings, t_cal0};
    cpu_lane_calibrated = true;
#if defined(__linux__) && defined(__GLIBC__)
    // Release load-time glibc heap arenas before any rank measures MemAvailable or faults 2 MiB THP
    // (covers multi-process --split layer where Pass 1 runs on every rank before Pass 2 begins).
    (void) malloc_trim(0);
#endif
    const NemoChonkScopedDevice dev_guard(owner_dev);

    cudaStream_t ps = bank_miss_stream ? bank_miss_stream : (miss_stream ? miss_stream.get() : s());
    SpeedStore store(auto_drafter_cache() / "speeds", gpu_identity(), cpu_exec ? cpu_exec->threads() : 0);
    const HostTierSpeeds sp = host_tier_speeds(store, cpu_exec.get(), moe_cpu_desc, moe_cpu_eligible, moe_slot_bytes,
                                               experts_file, [&] { return measure_pcie_h2d_gbps(ps); });
    pcie_h2d_gbps = sp.pcie_gbps;
    host_ddr_gbps = sp.ddr_gbps;
    disk_gbps = sp.disk_gbps;
    if (!cpu_exec) return;
    moe_cpu_cost = sp.cost;
    const size_t scr_b = (bank && bank->transient_scratch_slots() > 0 && max_moe_slot_bytes > 0)
                             ? (max_moe_slot_bytes * size_t(bank->transient_scratch_slots()))
                             : 0u;
    std::fprintf(stderr, "nemochonk: blocks %d..%d, host-tier CPU lane calibrated (%d/%d MoE, %d threads, %.1f MiB GPU scratch, "
                 "%.1f GB/s PCIe, %.1f GB/s DDR, %.1f GB/s disk, %.1f GB/s CPU)\n",
                 lo, hi - 1, sp.eligible, n_local_moe, cpu_exec->threads(), double(scr_b) / double(size_t(1) << 20),
                 pcie_h2d_gbps, host_ddr_gbps, disk_gbps, sp.cpu_gbps);
}

void NemoChonkCuda::detach_host_tier_from_bank(const char * what) {
    if (!drain_streams()) {
        throw std::runtime_error(std::string("nemochonk: CUDA stream drain failed ") + what);
    }
    clear_decode_graphs();
    require_usable();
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
    // Compare attached backing bytes against total/VRAM bytes expressed in the same tier-backing unit
    // (when size-class coalescing pads smaller layers up to their pool's max slot size, comparing raw
    // payload bytes would overestimate coverage by up to kHostTierDefaultCoalesceRatio).
    size_t tier_unit_total_b = 0;
    for (int mi = 0; mi < n_local_moe; ++mi) {
        if (host_tier->has_layer(mi)) tier_unit_total_b += host_tier->block_bytes(mi) * size_t(cfg.n_expert);
    }
    const size_t eff_total_b = (tier_unit_total_b > host_tier_total_experts_b) ? tier_unit_total_b : host_tier_total_experts_b;
    const size_t eff_vram_b = (eff_total_b > host_tier_total_experts_b && host_tier_total_experts_b > 0)
                                  ? std::min(eff_total_b,
                                             size_t(double(host_tier_vram_bank_b) *
                                                    (double(eff_total_b) / double(host_tier_total_experts_b))))
                                  : host_tier_vram_bank_b;
    const bool disjoint_cb = host_tier_disjoint_copy_back(attached_bytes, eff_total_b, eff_vram_b);
    const bool cb = disjoint_cb || host_tier_needs_copy_back(attached_bytes, eff_total_b, eff_vram_b);
    const bool true_partial_ram = tqllm::host_tier_partial_ram(attached_bytes, eff_total_b,
                                                               cb ? eff_vram_b : 0u);
    const bool full_disjoint = nemochonk_host_tier_full_disjoint(attached_bytes, eff_total_b, true_partial_ram);
    // The wider guard (up to 98 % coverage) is for FITQ 2.0 files; the others keep the 85 % limit.
    const bool scan_guard = fitq2_experts ? nemochonk_host_tier_scan_guard(attached_bytes, eff_total_b,
                                                                           eff_vram_b, true_partial_ram)
                                          : true_partial_ram;
    const bool eff_cb = cb || full_disjoint;
    const bool eff_decode_excl = full_disjoint || (true_partial_ram && !cb);
    const bool partial_ram = disjoint_cb || true_partial_ram;
    const bool high_ht_cap = host_tier_high_cap(host_tier_model_experts_b, host_tier_model_total_b);
    const bool discard_pages = host_tier_should_discard_pages(
        partial_ram, attached_bytes, eff_total_b,
        host_tier_model_experts_b, host_ram_bytes(), high_ht_cap);

    // Commit tier + bank state BEFORE exposing policy flags so a throw never leaves stale flags active.
    clear_decode_graphs();
    require_usable();
    host_tier->set_frequency_admission(scan_guard);
    bank->set_host_tier(host_tier.get(), /*prefetch=*/false, /*copy_back=*/eff_cb,
                        /*scan_bypass=*/scan_guard, /*decode_exclusive=*/eff_decode_excl);
    host_tier_partial_ram = partial_ram;
    host_tier_scan_bypass = scan_guard;
    host_tier_copy_back = eff_cb;
    host_tier_discard_pages->store(discard_pages, std::memory_order_relaxed);
    host_tier_enabled_in_bank = true;
    return true;
}

// The warm-up fills a bank with the first `slots` experts of the static order and the RAM tier with the ones after them.
// Slots of their own size do not take just any `slots` experts, so the ones that find a slot move to the front.
void NemoChonkCuda::seat_static_order(int mi) {
    if (!moe_bank[size_t(mi)].sized || bank->bank_ready(mi) || bank->slots(mi) >= cfg.n_expert || banks().lent().count(mi)) return;
    if (moe_static_order.size() < size_t(n_local_moe)) moe_static_order.resize(size_t(n_local_moe));
    auto & order = moe_static_order[size_t(mi)];
    if (int(order.size()) != cfg.n_expert) {
        order.resize(size_t(cfg.n_expert));
        std::iota(order.begin(), order.end(), 0);
    }
    std::vector<int> seated = bank->fit_subset(mi, order);
    std::vector<uint8_t> in(order.size(), 0);
    for (int e : seated) in[size_t(e)] = 1;
    for (int e : order) if (!in[size_t(e)]) seated.push_back(e);
    order = std::move(seated);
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
    const bool first_fit = !host_tier_fitted_once;
    const auto t_ht0 = std::chrono::steady_clock::now();
    // On first fit, release trimmed glibc load staging heap back to the OS BEFORE measuring MemAvailable
    // (on single-GPU or in-process split where calibrate_cpu_lane_once() has not yet trimmed).
#if defined(__linux__) && defined(__GLIBC__)
    if (first_fit) (void) malloc_trim(0);
#endif
    const size_t cur_avail = host_available_ram_bytes();
    const bool want_detach = before > 0 && cur_avail < host_tier_reserve_b;
    const size_t rem_downstream = (local_ranks > 1u && tp) ? size_t(std::max(0, tp->local_downstream())) : 0u;
    const size_t attach_reserve = nemochonk_host_tier_attach_reserve(
        host_tier_reserve_b, chunk_b, !first_fit, rem_downstream, host_tier_min_viable_chunks, local_ranks);
    const int target_add = !want_detach
        ? host_tier_attach_chunks(before, max_target, host_tier_min_viable_chunks,
                                  uint64_t(cur_avail), uint64_t(attach_reserve), uint64_t(chunk_b),
                                  first_fit, int(local_ranks))
        : 0;
    const bool want_attach = target_add > 0;
    host_tier_fitted_once = true;
    if (!want_detach && !want_attach) return;

    try {
        struct HtTimeGuard {
            LoadTimings & lt;
            bool record;
            std::chrono::steady_clock::time_point t0;
            ~HtTimeGuard() noexcept {
                if (record) {
                    lt.host_tier_init_ms +=
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                }
            }
        } ht_timer{load_timings, first_fit && before == 0, t_ht0};
        detach_host_tier_from_bank("before fitting host expert tier");
        // Reclaim clean GGUF page cache left over from load_weights() before faulting GiBs of 2 MiB THP
        // chunks (only when attaching, so mmap fallback retains cache if HostTier cannot attach).
        if (first_fit && want_attach) {
            for (const auto & m : maps) {
                if (m) (void) m->discard_pages();
            }
        }

        const bool high_ht_cap = host_tier_high_cap(host_tier_model_experts_b, host_tier_model_total_b);
        std::vector<size_t> tier_block_b(size_t(n_local_moe), 0);
        std::vector<int> vram_slots(size_t(n_local_moe), 0);
        for (int mi = 0; mi < n_local_moe; ++mi) {
            if (!host_tier->has_layer(mi)) continue;
            tier_block_b[size_t(mi)] = host_tier->block_bytes(mi);
            vram_slots[size_t(mi)] = bank->slots(mi);
        }
        const size_t missing_b = nemochonk_tier_missing_bytes(tier_block_b, vram_slots, cfg.n_expert);
        const bool fast_cold_warm =
            !want_detach && before == 0 && nemochonk_tier_preload(high_ht_cap, size_t(target_add) * chunk_b, missing_b) &&
            (!tp || tp->world() <= 1) &&
            host_tier_total_experts_b >= (size_t(1) << 30) && n_local_moe > 0;

        if (want_detach) {
            const size_t target = host_tier_reserve_b + chunk_b;
            for (int k = host_tier->chunks() - 1; k >= 0 && host_available_ram_bytes() < target; --k) {
                if (host_tier->attached(k)) free_host_tier_chunk(k, host_tier->detach(k));
            }
        } else if (!fast_cold_warm) {
            // Calibrate PCIe/DDR/CPU before pinning GiBs of host RAM to avoid page-compaction jitter.
            calibrate_cpu_lane_once();
            (void) attach_host_tier_chunks(target_add, attach_reserve, /*vram_floor=*/0, /*allow_thp=*/true);
        } else {
            calibrate_cpu_lane_once();

            struct BulkGuard {
                std::atomic<bool> * f;
                explicit BulkGuard(std::atomic<bool> * p) noexcept : f(p) {
                    if (f) f->store(true, std::memory_order_relaxed);
                }
                ~BulkGuard() noexcept {
                    if (f) f->store(false, std::memory_order_relaxed);
                }
            } bulk_guard(bulk_warming_flag.get());

            std::vector<size_t> cls_sizes;
            std::vector<int> layer_cls(size_t(n_local_moe), -1);
            std::vector<int> layer_cold(size_t(n_local_moe), 0);
            std::vector<int> est_cls_rooms;
            const int want_chunks = std::min(host_tier->chunks(), target_add);
            for (int mi = 0; mi < n_local_moe; ++mi) {
                const size_t sb = size_t(mi) < moe_slot_bytes.size() ? moe_slot_bytes[size_t(mi)] : 0u;
                const int cap = bank->slots(mi);
                if (!sb || cap >= cfg.n_expert || !host_tier->has_layer(mi)) continue;
                const size_t cb = host_tier->block_bytes(mi);
                auto it = std::find(cls_sizes.begin(), cls_sizes.end(), cb);
                int c_idx = -1;
                if (it == cls_sizes.end()) {
                    c_idx = int(cls_sizes.size());
                    cls_sizes.push_back(cb);
                    est_cls_rooms.push_back(want_chunks * host_tier->layer_per_chunk(mi));
                } else {
                    c_idx = int(it - cls_sizes.begin());
                }
                layer_cls[size_t(mi)] = c_idx;
                layer_cold[size_t(mi)] = cfg.n_expert - cap;
            }
            const auto quotas = nemochonk_fair_cold_quotas(layer_cold, layer_cls, est_cls_rooms, 32);

            int cuda_dev = owner_dev;
            if (cuda_dev < 0) (void) cudaGetDevice(&cuda_dev);
            constexpr size_t kMaxAhead = 3;
            struct QueuedChunk {
                char * ptr = nullptr;
                size_t mapped_b = 0;
            };
            struct PinnedChunkQueue {
                std::mutex mu;
                std::condition_variable cv_prod;
                std::condition_variable cv_cons;
                std::deque<QueuedChunk> ready;
                bool done = false;
                bool stop = false;
            } cq;

            std::thread alloc_thr([&] {
                try {
                    if (cuda_dev >= 0 && cudaSetDevice(cuda_dev) != cudaSuccess) {
                        (void) cudaGetLastError();
                    } else {
                        const size_t total_b = host_ram_bytes();
                        for (int k = 0; k < want_chunks; ++k) {
                            {
                                std::unique_lock<std::mutex> lk(cq.mu);
                                cq.cv_prod.wait(lk, [&] { return cq.stop || cq.ready.size() < kMaxAhead; });
                                if (cq.stop) break;
                            }
                            const size_t avail_b = host_available_ram_bytes();
                            if (avail_b < chunk_b || avail_b - chunk_b < attach_reserve) break;
                            size_t mapped_b = 0;
                            char * raw_m = alloc_raw_host_tier_chunk(
                                chunk_b, host_tier_reserve_b, /*allow_thp=*/true, mapped_b, avail_b, total_b);
                            if (!raw_m) break;
                            {
                                std::lock_guard<std::mutex> lk(cq.mu);
                                if (cq.stop) {
                                    free_raw_host_tier_chunk(raw_m, mapped_b);
                                    break;
                                }
                                cq.ready.push_back({raw_m, mapped_b});
                            }
                            cq.cv_cons.notify_one();
                        }
                    }
                } catch (...) {
                }
                {
                    std::lock_guard<std::mutex> lk(cq.mu);
                    cq.done = true;
                }
                cq.cv_cons.notify_all();
            });

            struct AllocJoinGuard {
                PinnedChunkQueue & q;
                std::thread & thr;
                ~AllocJoinGuard() noexcept {
                    {
                        std::lock_guard<std::mutex> lk(q.mu);
                        q.stop = true;
                    }
                    q.cv_prod.notify_all();
                    if (thr.joinable()) thr.join();
                    while (!q.ready.empty()) {
                        free_raw_host_tier_chunk(q.ready.front().ptr, q.ready.front().mapped_b);
                        q.ready.pop_front();
                    }
                }
            } join_guard{cq, alloc_thr};

            int next_chunk_k = 0;
            auto pop_and_attach_one = [&]() -> bool {
                while (next_chunk_k < host_tier->chunks() && host_tier->attached(next_chunk_k)) ++next_chunk_k;
                if (next_chunk_k >= host_tier->chunks()) return false;
                QueuedChunk qc{};
                {
                    std::unique_lock<std::mutex> lk(cq.mu);
                    cq.cv_cons.wait(lk, [&] { return !cq.ready.empty() || cq.done; });
                    if (cq.ready.empty()) return false;
                    qc = cq.ready.front();
                    cq.ready.pop_front();
                }
                cq.cv_prod.notify_one();
                const int k_idx = next_chunk_k++;
                if (size_t(k_idx) >= host_tier_chunk_mmap_bytes.size()) {
                    try {
                        host_tier_chunk_mmap_bytes.resize(size_t(k_idx) + 1u, 0u);
                    } catch (...) {
                        free_raw_host_tier_chunk(qc.ptr, qc.mapped_b);
                        throw;
                    }
                }
                host_tier_chunk_mmap_bytes[size_t(k_idx)] = qc.mapped_b;
                try {
                    host_tier->attach(k_idx, qc.ptr);
                } catch (...) {
                    free_host_tier_chunk(k_idx, qc.ptr);
                    throw;
                }
                return true;
            };

            auto prefetch_moe_layer_pages = [&](int mi) {
                if (mi < 0 || size_t(mi) >= moe_tensor_names.size()) return;
                const auto & [up_n, dn_n] = moe_tensor_names[size_t(mi)];
                for (const auto & mp : maps) {
                    if (!mp) continue;
                    if (!up_n.empty()) mp->prefetch_tensor(up_n);
                    if (!dn_n.empty()) mp->prefetch_tensor(dn_n);
                }
            };
            auto release_moe_layer_pages = [&](int mi) {
                if (mi < 0 || size_t(mi) >= moe_tensor_names.size()) return;
                const auto & [up_n, dn_n] = moe_tensor_names[size_t(mi)];
                for (const auto & mp : maps) {
                    if (!mp) continue;
                    if (!up_n.empty()) mp->release_tensor(up_n);
                    if (!dn_n.empty()) mp->release_tensor(dn_n);
                }
            };

            prefetch_moe_layer_pages(0);
            while (host_tier->attached_chunks() < host_tier_min_viable_chunks) {
                if (!pop_and_attach_one()) break;
            }
            if (host_tier->attached_chunks() >= host_tier_min_viable_chunks) {
                const auto t_warm0 = std::chrono::steady_clock::now();
                int warm_vram = 0, warm_ram = 0;
                for (int mi = 0; mi < n_local_moe; ++mi) {
                    if (mi + 1 < n_local_moe) prefetch_moe_layer_pages(mi + 1);
                    if (size_t(mi) >= moe_slot_bytes.size() || !moe_slot_bytes[size_t(mi)]) continue;
                    seat_static_order(mi);
                    const int cap = bank->slots(mi);
                    bool touched_mi = false;
                    if (cap > 0 && cap < cfg.n_expert && !bank->bank_ready(mi) && !banks().lent().count(mi)) {
                        std::vector<int> hot_ids;
                        hot_ids.reserve(size_t(cap));
                        if (size_t(mi) < moe_static_order.size() && int(moe_static_order[size_t(mi)].size()) == cfg.n_expert) {
                            hot_ids.assign(moe_static_order[size_t(mi)].begin(),
                                           moe_static_order[size_t(mi)].begin() + ptrdiff_t(cap));
                        } else {
                            for (int e = 0; e < cap; ++e) hot_ids.push_back(e);
                        }
                        (void) bank->prepare_for_compute(mi, hot_ids);
                        warm_vram += cap;
                        touched_mi = true;
                    }
                    const int want_mi = quotas[size_t(mi)];
                    if (want_mi > 0) {
                        std::vector<int> cold_ids;
                        cold_ids.reserve(size_t(want_mi));
                        if (size_t(mi) < moe_static_order.size() && int(moe_static_order[size_t(mi)].size()) == cfg.n_expert) {
                            const auto & ord = moe_static_order[size_t(mi)];
                            for (int i = 0; i < want_mi; ++i) cold_ids.push_back(ord[size_t(cap + i)]);
                        } else {
                            for (int i = 0; i < want_mi; ++i) cold_ids.push_back(cap + i);
                        }
                        size_t at = 0;
                        while (at < cold_ids.size()) {
                            const int rem = int(cold_ids.size() - at);
                            while (host_tier->room(mi) < rem) {
                                if (!pop_and_attach_one()) break;
                            }
                            const int avail = host_tier->room(mi);
                            if (avail <= 0) break;
                            const int take = std::min(rem, avail);
                            std::vector<int> batch(cold_ids.begin() + ptrdiff_t(at),
                                                   cold_ids.begin() + ptrdiff_t(at + size_t(take)));
                            std::sort(batch.begin(), batch.end());
                            host_tier->ensure(mi, batch, [] {});
                            host_tier->unpin_all();
                            warm_ram += take;
                            at += size_t(take);
                        }
                        touched_mi = true;
                    }
                    if (touched_mi) release_moe_layer_pages(mi);
                }
                if (!drain_streams()) {
                    throw std::runtime_error("nemochonk: CUDA stream drain failed after pre-warming GPU expert banks");
                }
                while (host_tier->attached_chunks() < want_chunks) {
                    if (!pop_and_attach_one()) break;
                }
                const double warm_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_warm0).count();
                if (warm_vram > 0 || warm_ram > 0) {
                    std::fprintf(stderr, "nemochonk: blocks %d..%d, pre-warmed %d VRAM + %d pinned-RAM experts in %.1f s\n",
                                 lo, hi - 1, warm_vram, warm_ram, warm_s);
                }
            }
        }

        const int attached = host_tier->attached_chunks();
        if (!fast_cold_warm && before == 0 && attached > 0 && !high_ht_cap && (!tp || tp->world() <= 1) &&
            host_tier_total_experts_b >= (size_t(1) << 30)) {
            const auto t_warm0 = std::chrono::steady_clock::now();
            int warm_vram = 0, warm_ram = 0;
            for (int mi = 0; mi < n_local_moe; ++mi) {
                if (size_t(mi) >= moe_slot_bytes.size() || !moe_slot_bytes[size_t(mi)]) continue;
                seat_static_order(mi);
                const int cap = bank->slots(mi);
                if (cap <= 0 || cap >= cfg.n_expert || bank->bank_ready(mi)) continue;
                std::vector<int> hot_ids;
                hot_ids.reserve(size_t(cap));
                if (size_t(mi) < moe_static_order.size() && int(moe_static_order[size_t(mi)].size()) == cfg.n_expert) {
                    hot_ids.assign(moe_static_order[size_t(mi)].begin(),
                                   moe_static_order[size_t(mi)].begin() + ptrdiff_t(cap));
                } else {
                    for (int e = 0; e < cap; ++e) hot_ids.push_back(e);
                }
                (void) bank->prepare_for_compute(mi, hot_ids);
                warm_vram += cap;
            }
            if (!drain_streams()) {
                throw std::runtime_error("nemochonk: CUDA stream drain failed after pre-warming GPU expert banks");
            }
            for (const auto & mp : maps) {
                if (mp) (void) mp->discard_pages();
            }
            constexpr int kWarmStep = 32;
            for (int off = 0; off < cfg.n_expert; off += kWarmStep) {
                bool any_room = false;
                for (int mi = 0; mi < n_local_moe; ++mi) {
                    if (size_t(mi) >= moe_slot_bytes.size() || !moe_slot_bytes[size_t(mi)]) continue;
                    const int cap = bank->slots(mi);
                    if (cap >= cfg.n_expert || !host_tier->has_layer(mi)) continue;
                    const int cold_total = cfg.n_expert - cap;
                    if (off >= cold_total) continue;
                    const int n_take = std::min({kWarmStep, cold_total - off, host_tier->room(mi)});
                    if (n_take <= 0) continue;
                    std::vector<int> cold_batch;
                    cold_batch.reserve(size_t(n_take));
                    if (size_t(mi) < moe_static_order.size() && int(moe_static_order[size_t(mi)].size()) == cfg.n_expert) {
                        const auto & ord = moe_static_order[size_t(mi)];
                        for (int i = 0; i < n_take; ++i) cold_batch.push_back(ord[size_t(cap + off + i)]);
                    } else {
                        for (int i = 0; i < n_take; ++i) cold_batch.push_back(cap + off + i);
                    }
                    host_tier->ensure(mi, cold_batch, [] {});
                    host_tier->unpin_all();
                    warm_ram += n_take;
                    any_room = true;
                }
                for (const auto & mp : maps) {
                    if (mp) (void) mp->discard_pages();
                }
                if (!any_room) break;
            }
            const double warm_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_warm0).count();
            if (warm_vram > 0 || warm_ram > 0) {
                std::fprintf(stderr, "nemochonk: blocks %d..%d, pre-warmed %d VRAM + %d pinned-RAM experts in %.1f s\n",
                             lo, hi - 1, warm_vram, warm_ram, warm_s);
            }
        }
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
    trim_cuda_mempool();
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

bool NemoChonkCuda::drain_streams() noexcept {
    const auto main_err = stream ? cudaStreamSynchronize(stream.get()) : cudaSuccess;
    const auto miss_err = bank_miss_stream ? cudaStreamSynchronize(bank_miss_stream)
                                           : (miss_stream ? cudaStreamSynchronize(miss_stream.get()) : cudaSuccess);
    const auto d2h_err = d2h_stream ? cudaStreamSynchronize(d2h_stream.get()) : cudaSuccess;
    const bool drip_ok = bank ? bank->quiesce_drip_noexcept() : true;
    cpu_out_up.settle();
    mtp_embed_up.settle();
    graph_pos_up.settle();
    for (auto & f : lot_slots_up) f.settle();
    for (auto & f : x3_dedup_up) f.settle();
    return main_err == cudaSuccess && miss_err == cudaSuccess && d2h_err == cudaSuccess && drip_ok;
}

void NemoChonkCuda::clear_pending_verify() noexcept {
    if (verify_pending.active && bank) {
        for (int mi = 0; mi < n_local_moe; ++mi) {
            try { bank->commit_verify_heat(mi, nullptr, 0, 0); } catch (...) {}
        }
    }
    pending_async_promotes.clear();
    verify_pending = VerifyPending{};
}

void NemoChonkCuda::fail() noexcept {
    valid = false;
    first_logits_ready = false;
    local_preload_pending = false;
    preload_paused = false;
    preload_paused_free_b = 0;
    lent_retry_pending = false;
    cluster_preload_pending.store(false, std::memory_order_release);
    if (tp) {
        unusable.store(true, std::memory_order_release);
        tp->shutdown();
    }
    if (!drain_streams()) unusable.store(true, std::memory_order_release);
    pf_session = PrefillSession{};
    pending_images.clear();
    active_images.clear();
    pc_drop_all();
    pc_park.clear();
    mtp.kv_pos = 0;
    mtp.has_prev_h = false;
    mtp.pending_toks.clear();
    pending_async_promotes.clear();
    clear_pending_verify();
    clear_decode_graphs();
}

bool NemoChonkCuda::preload_layer_eligible(int mi) const {
    return bank && mi >= 0 && size_t(mi) < moe_full_slot_of_dev.size() &&
           moe_full_slot_of_dev[size_t(mi)] != nullptr &&
           bank->slots(mi) >= cfg.n_expert &&
           !(bank_owner && bank_owner->lent().count(mi) != 0);
}

bool NemoChonkCuda::has_actionable_idle_work() const {
    return !unusable.load(std::memory_order_acquire) &&
           (local_preload_pending || (bank && bank->refill_queued()) ||
            (lent_retry_pending && bank_owner && !bank_owner->lent().empty()));
}

bool NemoChonkCuda::tp_any_flag(bool local_flag, bool throw_on_lost) {
    if (!tp) return local_flag;
    if (!tp->alive()) {
        if (throw_on_lost) throw std::runtime_error("nemochonk: layer split lost a peer rank");
        fail();
        return false;
    }
    int32_t mine = local_flag ? 1 : 0;
    std::vector<int32_t> all(size_t(tp->world()), 0);
    try {
        tp->ctl_all_gather(&mine, all.data(), sizeof(mine));
    } catch (...) {
        if (throw_on_lost) throw;
        fail();
        return false;
    }
    if (!tp->alive()) {
        if (throw_on_lost) throw std::runtime_error("nemochonk: layer split lost a peer rank");
        fail();
        return false;
    }
    for (int32_t v : all) if (v != 0) return true;
    return false;
}

void NemoChonkCuda::refresh_preload_state_local(bool reset_cursor) {
    if (reset_cursor) {
        preload_cursor.reset();
        preload_paused = false;
        preload_paused_free_b = 0;
        if (bank) preload_seen_drops = bank->stats().bank_drops;
    }
    if (!bank || unusable) {
        local_preload_pending = false;
        return;
    }
    auto holds_all = [this](int mi) { return preload_layer_eligible(mi); };
    auto is_resident = [this](int mi, int e) { return bank->resident(mi, e); };
    local_preload_pending = preload_cursor.has_remaining(n_local_moe, cfg.n_expert, holds_all, is_resident);
}

void NemoChonkCuda::init_background_preload(bool sync_tp) {
    preload_initialized = true;
    preload_layers_target = 0;
    preload_t0 = std::chrono::steady_clock::now();
    refresh_preload_state_local(/*reset_cursor=*/true);
    if (bank && !unusable) {
        size_t bytes = 0;
        for (int mi = 0; mi < n_local_moe; ++mi) {
            if (preload_layer_eligible(mi)) {
                ++preload_layers_target;
                bytes += moe_bank_bytes(mi, cfg.n_expert);
            }
        }
        if (local_preload_pending && (bytes >> 30)) {
            std::fprintf(stderr, "nemochonk: loading %.1f GiB of experts to the GPU in the background\n",
                         double(bytes) / double(size_t(1) << 30));
        }
    }
    const bool any = sync_tp ? tp_any_flag(has_actionable_idle_work(), /*throw_on_lost=*/true)
                             : has_actionable_idle_work();
    cluster_preload_pending.store(any, std::memory_order_release);
}

void NemoChonkCuda::preload_full_banks_step_local(bool throw_on_error) {
    if (!bank || unusable || !local_preload_pending) return;
    const NemoChonkScopedDevice dev_guard(owner_dev);
    // If an intervening request dropped a bank behind the cursor, rewind so we revisit evicted layers.
    const uint64_t cur_drops = bank->stats().bank_drops;
    if (cur_drops != preload_seen_drops) {
        preload_cursor.reset();
        preload_seen_drops = cur_drops;
    }
    auto holds_all = [this](int mi) { return preload_layer_eligible(mi); };
    auto is_resident = [this](int mi, int e) { return bank->resident(mi, e); };
    const int saved_layer = preload_cursor.layer;
    const int saved_expert = preload_cursor.next_expert;
    std::vector<int> ids;
    const int mi = preload_cursor.next_batch(n_local_moe, cfg.n_expert, kNemoChonkPreloadBatch,
                                             holds_all, is_resident, ids);
    if (mi >= 0 && !ids.empty()) {
        // Plan unbuilt banks before calling prepare() so transient VRAM pressure lowering choose_cap(mi)
        // below E (or below 32) pauses cleanly instead of building a stunted bank or throwing "active set exceeds slots".
        NemoChonkSlotPlanGuard plan_guard(*bank, mi);
        if (!bank->bank_ready(mi) && plan_guard.cap < cfg.n_expert) {
            if (throw_on_error) {
                throw std::runtime_error("nemochonk: insufficient VRAM to preload full bank on layer " +
                                         std::to_string(mi));
            }
            trim_cuda_mempool();
            preload_cursor.layer = saved_layer;
            preload_cursor.next_expert = saved_expert;
            local_preload_pending = false;
            preload_paused = true;
            preload_paused_free_b = device_free_bytes();
            std::fprintf(stderr, "nemochonk: background expert preload paused on layer %d "
                         "(planned %d/%d slots under VRAM pressure)\n",
                         mi, plan_guard.cap, cfg.n_expert);
            return;
        }
        const uint64_t drops_before = bank->stats().bank_drops;
        try {
            (void) bank->prepare(mi, ids);
            bank->wait_misses();
            synchronize();
        } catch (const std::exception & e) {
            if (throw_on_error) throw;
            const bool is_oom = dynamic_cast<const std::bad_alloc *>(&e) != nullptr ||
                                std::strstr(e.what(), "out of memory") != nullptr;
            const cudaError_t cerr = cudaGetLastError();
            const bool cuda_ok = (cerr == cudaSuccess || cerr == cudaErrorMemoryAllocation);
            if (!is_oom || !cuda_ok || unusable || (tp && !tp->alive()) || !drain_streams()) {
                fail();
                throw;
            }
            // Resource pressure (OOM): restore cursor so a later regrow/free can retry, and pause preload.
            trim_cuda_mempool();
            preload_cursor.layer = saved_layer;
            preload_cursor.next_expert = saved_expert;
            local_preload_pending = false;
            preload_paused = true;
            preload_paused_free_b = device_free_bytes();
            std::fprintf(stderr, "nemochonk: background expert preload paused on layer %d: %s\n", mi, e.what());
            return;
        } catch (...) {
            if (throw_on_error) throw;
            fail();
            throw;
        }
        preload_seen_drops = bank->stats().bank_drops;
        if (preload_seen_drops != drops_before) {
            // Building this bank evicted an earlier bank under VRAM pressure: invalidate graphs and pause
            // background preload so it never oscillates between evicting and reloading full banks.
            std::fill(moe_full_gen.begin(), moe_full_gen.end(), 0u);
            clear_decode_graphs();
            trim_cuda_mempool();
            preload_cursor.reset();
            local_preload_pending = false;
            preload_paused = true;
            preload_paused_free_b = device_free_bytes();
            if (!throw_on_error) {
                std::fprintf(stderr, "nemochonk: background expert preload paused on layer %d (VRAM bank eviction)\n",
                             mi);
            }
            return;
        }
        local_preload_pending = preload_cursor.has_remaining(n_local_moe, cfg.n_expert, holds_all, is_resident);
    } else {
        local_preload_pending = false;
    }
    if (!local_preload_pending && preload_layers_target > 0) {
        int loaded_layers = 0;
        std::vector<int> slot_of;
        for (int l = 0; l < n_local_moe; ++l) {
            if (preload_layer_eligible(l) && bank->bank_ready(l) && bank->full_bank(l, slot_of)) {
                ++loaded_layers;
            }
        }
        if (loaded_layers > 0) {
            std::fprintf(stderr, "nemochonk: loaded every expert of %d of %d MoE layers to the GPU in %.1f s\n",
                         loaded_layers, n_local_moe,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - preload_t0).count());
        }
        preload_layers_target = 0;
    }
}

void NemoChonkCuda::maybe_retry_paused_preload() noexcept {
    if (unusable.load(std::memory_order_acquire) || !preload_initialized) return;
    try {
        if (preload_paused && bank) {
            const NemoChonkScopedDevice dev_guard(owner_dev);
            trim_cuda_mempool();
            if (device_free_bytes() > preload_paused_free_b) {
                refresh_preload_state_local(/*reset_cursor=*/true);
            }
        }
        const bool any_more = tp_any_flag(has_actionable_idle_work(), /*throw_on_lost=*/false);
        cluster_preload_pending.store(any_more, std::memory_order_release);
    } catch (...) {
        if (tp) fail();
    }
}

void NemoChonkCuda::finish_preload_for_prompt(size_t new_tokens) {
    // Never early-return on `!bank`: on asymmetric --split layer where a rank owns 0 MoE layers, every rank
    // must still enter the completion collective below so collectives stay synchronized.
    if (unusable || !preload_initialized ||
        !nemochonk_finish_preload_for_prompt(new_tokens, cfg.n_expert, cfg.n_expert_used)) {
        return;
    }
    if (bank && !local_preload_pending && !preload_paused &&
        bank->stats().bank_drops != preload_seen_drops) {
        refresh_preload_state_local(/*reset_cursor=*/true);
    }
    while (local_preload_pending) {
        if (!tp && prefill_cancelled()) {
            cluster_preload_pending.store(true, std::memory_order_release);
            throw PrefillCancelled();
        }
        preload_full_banks_step_local(/*throw_on_error=*/false);
    }
    const bool any_more = tp_any_flag(has_actionable_idle_work(), /*throw_on_lost=*/true);
    cluster_preload_pending.store(any_more, std::memory_order_release);
}

void NemoChonkCuda::preload_full_banks() {
    // Initialize even on bankless ranks (!bank) so preload_initialized stays symmetric across split ranks.
    if (!preload_initialized) {
        init_background_preload(/*sync_tp=*/false);
    } else {
        refresh_preload_state_local(/*reset_cursor=*/true);
    }
    while (local_preload_pending) {
        preload_full_banks_step_local(/*throw_on_error=*/true);
    }
    cluster_preload_pending.store(has_actionable_idle_work(), std::memory_order_release);
}

bool NemoChonkCuda::bank_full_for_layer(int layer) const {
    if (!bank || layer < lo || layer >= hi) return false;
    std::vector<int> slot_of;
    const int mi = local[size_t(layer - lo)].moe_idx;
    return mi >= 0 && bank->bank_ready(mi) && bank->full_bank(mi, slot_of);
}

int NemoChonkCuda::bank_capacity_for_layer(int layer) const {
    if (!bank || layer < lo || layer >= hi) return 0;
    const int mi = local[size_t(layer - lo)].moe_idx;
    return mi >= 0 ? bank->slots(mi) : 0;
}

}  // namespace tqllm
