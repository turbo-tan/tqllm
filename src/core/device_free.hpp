#pragma once
// Free device memory a plan can count on. Unified-memory GPUs (GB10) report the page cache as used in cudaMemGetInfo
// (121 GiB total, 2.9 GiB "free" with 97 GiB available), so their free memory comes from /proc/meminfo MemAvailable.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstddef>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <mutex>
#include <set>
#include <string>
#include <stdexcept>
#include <vector>
#include "platform/os_file.hpp"

namespace tqllm {
// MemAvailable from /proc/meminfo text, in bytes (0 if absent).
inline size_t meminfo_available(const std::string & text) {
    const auto at = text.find("MemAvailable:");
    if (at == std::string::npos) return 0;
    return size_t(std::stoull(text.substr(at + 13))) * 1024;
}
// Host RAM a plan can count on: physical memory, capped by the container's cgroup limit (v2 memory.max, v1
// memory.limit_in_bytes; "max" or an absurd v1 value = no limit). A RunPod pod reported 944 GB physical with a 117 GB
// limit, so a pinned expert pack sized from the physical figure pushed the cgroup into reclaim.
inline size_t host_ram_limit(size_t physical, const std::string & cgroup_limit) {
    if (cgroup_limit.empty() || cgroup_limit.compare(0, 3, "max") == 0) return physical;
    size_t limit = 0;
    try { limit = size_t(std::stoull(cgroup_limit)); } catch (...) { return physical; }
    return limit > 0 && limit < physical ? limit : physical;
}
// cgroup v2 path of this process from /proc/self/cgroup text ("0::/user.slice/x.scope" -> "/user.slice/x.scope")
inline std::string cgroup_v2_path(const std::string & proc_self_cgroup) {
    const auto at = proc_self_cgroup.find("0::");
    if (at == std::string::npos) return "";
    const auto end = proc_self_cgroup.find('\n', at);
    return proc_self_cgroup.substr(at + 3, end == std::string::npos ? std::string::npos : end - at - 3);
}
// this process's host RAM limit: physical memory capped by the tightest memory.max on its cgroup path (v2; a container
// with its own cgroup namespace sees "/"), else the v1 limit
inline size_t host_ram_bytes() {
    const auto read = [](const std::string & f) { std::ifstream in(f); return in ? std::string(std::istreambuf_iterator<char>(in), {}) : std::string(); };
    size_t ram = tqllm::os::physical_ram_bytes();
    std::string path = cgroup_v2_path(read("/proc/self/cgroup"));
    for (;;) {
        ram = host_ram_limit(ram, read("/sys/fs/cgroup" + (path == "/" ? std::string() : path) + "/memory.max"));
        if (path.empty() || path == "/") break;
        const auto slash = path.rfind('/'); path = slash == 0 ? "/" : path.substr(0, slash);
    }
    return host_ram_limit(ram, read("/sys/fs/cgroup/memory/memory.limit_in_bytes"));
}
// File-backed bytes pinned by this process via cudaHostRegister (read-only mmap tables such as PLE):
// pin_user_pages keeps those pages out of reclaim without deducting them from /proc/meminfo MemAvailable or
// cgroup non-reclaimable totals, so callers track their registered spans here and host_available_bytes() /
// usable_free_bytes() subtract them.
inline std::atomic<size_t> & registered_file_bytes() {
    static std::atomic<size_t> bytes{0};
    return bytes;
}
inline void note_registered_file_bytes(size_t bytes) noexcept {
    registered_file_bytes().fetch_add(bytes, std::memory_order_relaxed);
}
inline void unnote_registered_file_bytes(size_t bytes) noexcept {
    auto & cur = registered_file_bytes();
    size_t v = cur.load(std::memory_order_relaxed);
    while (!cur.compare_exchange_weak(v, v > bytes ? v - bytes : 0, std::memory_order_relaxed)) {}
}
// What a cgroup with limit `limit_text` (memory.max) and usage `stat_text` (memory.stat) can still give this process:
// the limit less what reclaim cannot free: anon, shmem (CUDA pinned host memory is shmem: a tqserve OOM-killed in a 64 GB
// scope held 64.4 GB of shmem-rss and 2.3 GB anon), kernel, and socket memory; the rest of the file cache is reclaimable.
// SIZE_MAX with no limit. /proc/meminfo's MemAvailable is the whole machine's figure: a server in a 64 GB scope on a
// 125 GB box saw 110 GB "available" and sized its pinned host buffers from that.
inline size_t cgroup_available(const std::string & limit_text, const std::string & stat_text) {
    const size_t limit = host_ram_limit(SIZE_MAX, limit_text);
    if (limit == SIZE_MAX || limit >= (size_t(1) << 62)) return SIZE_MAX;
    size_t held = 0;
    for (const char * key : {"anon ", "shmem ", "kernel ", "sock "}) {
        for (size_t at = 0; (at = stat_text.find(key, at)) != std::string::npos; at += 1) {
            if (at == 0 || stat_text[at - 1] == '\n') { try { held += size_t(std::stoull(stat_text.substr(at + std::char_traits<char>::length(key)))); } catch (...) {} break; }
        }
    }
    return held < limit ? limit - held : 0;
}
// cgroup v1 remaining headroom: limit_in_bytes minus non-reclaimable memory (total_rss + total_shmem from memory.stat,
// else usage_in_bytes minus total_inactive_file). Returns SIZE_MAX when no finite v1 limit is active.
inline size_t cgroup_v1_available(const std::string & limit_text, const std::string & usage_text,
                                  const std::string & stat_text) {
    const size_t limit = host_ram_limit(SIZE_MAX, limit_text);
    if (limit == SIZE_MAX || limit >= (size_t(1) << 62)) return SIZE_MAX;
    auto find_stat = [&](const char * key, size_t & out) -> bool {
        for (size_t at = 0; (at = stat_text.find(key, at)) != std::string::npos; at += 1) {
            if (at == 0 || stat_text[at - 1] == '\n') {
                try { out = size_t(std::stoull(stat_text.substr(at + std::char_traits<char>::length(key)))); return true; }
                catch (...) { return false; }
            }
        }
        return false;
    };
    size_t rss = 0, shmem = 0;
    if (find_stat("total_rss ", rss) || find_stat("rss ", rss)) {
        if (!find_stat("total_shmem ", shmem)) (void) find_stat("shmem ", shmem);
        const size_t held = rss + shmem;
        return held < limit ? limit - held : 0;
    }
    const size_t usage = host_ram_limit(SIZE_MAX, usage_text);
    if (usage != SIZE_MAX) {
        size_t inact = 0;
        if (!find_stat("total_inactive_file ", inact)) (void) find_stat("inactive_file ", inact);
        const size_t held = usage > inact ? usage - inact : 0;
        return held < limit ? limit - held : 0;
    }
    return limit;
}
// host RAM this process can still take: MemAvailable, capped by every limited cgroup on its path (cgroup_available / v1)
inline size_t host_available_bytes(const std::string & meminfo_text) {
    const auto read = [](const std::string & f) { std::ifstream in(f); return in ? std::string(std::istreambuf_iterator<char>(in), {}) : std::string(); };
    size_t avail = meminfo_available(meminfo_text);
    std::string path = cgroup_v2_path(read("/proc/self/cgroup"));
    for (;;) {
        const std::string dir = "/sys/fs/cgroup" + (path == "/" ? std::string() : path);
        avail = std::min(avail, cgroup_available(read(dir + "/memory.max"), read(dir + "/memory.stat")));
        if (path.empty() || path == "/") break;
        const auto slash = path.rfind('/'); path = slash == 0 ? "/" : path.substr(0, slash);
    }
    avail = std::min(avail, cgroup_v1_available(read("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
                                                read("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
                                                read("/sys/fs/cgroup/memory/memory.stat")));
    const size_t reg = registered_file_bytes().load(std::memory_order_relaxed);
    return avail > reg ? avail - reg : 0;
}
// Cross-platform available host RAM capped by the process RAM limit (Linux /proc/meminfo + cgroup, Windows GlobalMemoryStatusEx).
inline size_t host_available_ram_bytes() {
    const size_t limit = host_ram_bytes();
    std::ifstream mi("/proc/meminfo");
    if (mi) {
        const std::string text((std::istreambuf_iterator<char>(mi)), std::istreambuf_iterator<char>());
        if (!text.empty()) {
            const size_t avail = host_available_bytes(text);
            return limit ? std::min(avail, limit) : avail;
        }
    }
    const size_t os_avail = tqllm::os::available_ram_bytes();
    const size_t reg = registered_file_bytes().load(std::memory_order_relaxed);
    const size_t avail = os_avail > reg ? os_avail - reg : 0;
    return limit ? std::min(avail, limit) : avail;
}
// True under WSL / WSL2 (Linux kernel banner contains "Microsoft" / "microsoft").
inline bool is_wsl() {
    static const bool wsl = [] {
        std::ifstream v("/proc/version");
        std::string l;
        std::getline(v, l);
        return l.find("icrosoft") != std::string::npos;
    }();
    return wsl;
}
inline size_t usable_free_bytes(size_t cuda_free, size_t total, bool integrated, const std::string & meminfo) {
    const size_t mi = meminfo_available(meminfo);
    const size_t reg = registered_file_bytes().load(std::memory_order_relaxed);
    const size_t mi_avail = mi > reg ? mi - reg : 0;
    return integrated ? std::min(total, std::max(cuda_free, mi_avail)) : cuda_free;
}
// --vram-budget: this process's own ceiling on every device, in bytes (0: none). Everything an engine sizes from free memory
// asks device_free_bytes() (device_free_cuda.hpp), which never says more than the ceiling leaves, so one place keeps it for
// all of them. Before, NemoChonk checked it in seven places and forgot it where the K/V grows; the other engines ignored it.
inline std::atomic<size_t> & vram_ceiling() {
    static std::atomic<size_t> bytes{0};
    return bytes;
}
// What a backend must read before the first allocation under a ceiling (builtin_cuda.cpp sets it with the engines).
inline void (*& on_vram_ceiling())() {
    static void (*start)() = nullptr;
    return start;
}
// Holds a ceiling (0: none) for as long as it lives: one per model, also when its load throws. With several, the lowest counts.
class VramBudget {
    struct Held { std::mutex mu; std::multiset<size_t> bytes; };
    static Held & held() { static Held h; return h; }
    static void apply(const Held & h) { vram_ceiling() = h.bytes.empty() ? 0 : *h.bytes.begin(); }
    size_t bytes_;
public:
    explicit VramBudget(size_t bytes) : bytes_(bytes) {
        if (!bytes_) return;
        if (on_vram_ceiling()) on_vram_ceiling()();
        auto & h = held();
        std::lock_guard<std::mutex> lk(h.mu);
        h.bytes.insert(bytes_);
        apply(h);
    }
    ~VramBudget() {
        if (!bytes_) return;
        auto & h = held();
        std::lock_guard<std::mutex> lk(h.mu);
        h.bytes.erase(h.bytes.find(bytes_));
        apply(h);
    }
    VramBudget(const VramBudget &) = delete;
    VramBudget & operator=(const VramBudget &) = delete;
};
// A card's size as a plan may see it.
inline size_t size_under_ceiling(size_t total) {
    const size_t ceiling = vram_ceiling();
    return ceiling ? std::min(total, ceiling) : total;
}
inline size_t room_under(size_t ceiling, size_t used) {
    return !ceiling ? std::numeric_limits<size_t>::max() : ceiling > used ? ceiling - used : 0;
}
constexpr size_t kHostRamKeep = size_t(2) << 30;  // left available after a pinned host buffer
inline bool host_ram_fits(size_t need_bytes, size_t available_bytes, size_t min_keep_bytes = kHostRamKeep) {
    return !available_bytes || !need_bytes || (need_bytes <= available_bytes && available_bytes - need_bytes >= min_keep_bytes);
}
inline std::pair<std::mutex, std::vector<std::function<void()>>> & host_reclaim_hooks() {
    static std::pair<std::mutex, std::vector<std::function<void()>>> h;
    return h;
}
inline void register_host_reclaim(std::function<void()> fn) {
    auto & [mu, fns] = host_reclaim_hooks();
    std::lock_guard<std::mutex> lk(mu);
    fns.push_back(std::move(fn));
}
inline void reclaim_host_caches() {
    std::vector<std::function<void()>> fns;
    {
        auto & [mu, reg] = host_reclaim_hooks();
        std::lock_guard<std::mutex> lk(mu);
        fns = reg;
    }
    for (auto & fn : fns) fn();
}
inline void require_host_ram_for(const char * what, size_t need_bytes, size_t min_keep_bytes = kHostRamKeep) {
    auto read_avail = [] {
        std::ifstream mi("/proc/meminfo");
        const std::string text = mi ? std::string(std::istreambuf_iterator<char>(mi), {}) : std::string();
        return text.empty() ? size_t(0) : host_available_bytes(text);
    };
    size_t avail = read_avail();
    if (!host_ram_fits(need_bytes, avail, min_keep_bytes)) {
        reclaim_host_caches();
        avail = read_avail();
    }
    if (!host_ram_fits(need_bytes, avail, min_keep_bytes))
        throw std::runtime_error(std::string("out of memory: ") + what + " needs " + std::to_string(need_bytes >> 20) +
                                 " MB, only " + std::to_string(avail >> 20) + " MB host RAM available");
}
}  // namespace tqllm
