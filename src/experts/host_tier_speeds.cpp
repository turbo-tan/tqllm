#include "host_tier_speeds.hpp"

#include "gguf.hpp"
#include "os_file.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>

namespace tqllm {
namespace {
std::string hash_name(const std::string & s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    char hex[20];
    std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(h));
    return hex;
}
// What a CPU timing depends on: the kernels (types, activation, layout) and the bytes of each part.
std::string class_name(const HostTierCpuLayerDesc & d) {
    uint32_t clamp_bits = 0;
    std::memcpy(&clamp_bits, &d.relu_clamp, sizeof clamp_bits);
    const bool is_fitq2 = (d.gate_type == GGML_FITQ2_EXPS || d.up_type == GGML_FITQ2_EXPS ||
                           d.down_type == GGML_FITQ2_EXPS);
    char name[256];
    std::snprintf(name, sizeof name, "%s_%u_%u_%u_%u_%u_%08x_%zu_%zu_%zu_%zu_%zu_%zu",
                  is_fitq2 ? "class_fq2k3" : "class", d.gate_type, d.up_type, d.down_type,
                  unsigned(d.activation), unsigned(d.down_col_major), clamp_bits, d.piece[0], d.piece[1], d.piece[2], d.piece[3],
                  d.piece[4], d.piece[5]);
    std::string s = name;
    if (d.ff > 0) s += "_f" + std::to_string(d.ff);
    if (d.widths.any())  // padded slots: the experts' widths count, not the slot size alone
        for (const auto & w : d.widths.up_down) s += '_' + std::to_string(w[0]) + '.' + std::to_string(w[1]);
    if (d.compact_sized && d.compact_sized->experts_count() > 0) {
        const int ne = d.compact_sized->experts_count();
        s += "_csz" + std::to_string(d.compact_sized->bytes(ne) / size_t(ne));
    }
    return s;
}
std::string cpu_model_name() {
    std::ifstream ci("/proc/cpuinfo");
    for (std::string line; std::getline(ci, line);)
        if (line.rfind("model name", 0) == 0) return line;
    return {};
}
}  // namespace

SpeedStore::SpeedStore(const std::filesystem::path & dir, const std::string & gpu, int cpu_threads)
    : machine_("host-tier-speeds-v1|" + gpu + "|t" + std::to_string(cpu_threads) + "|" + cpu_model_name()) {
    path_ = dir / ("speeds-" + hash_name(machine_) + ".txt");
    std::ifstream in(path_);
    std::string line;
    if (!std::getline(in, line) || line != machine_) return;  // no file yet, or another machine with the same hash
    while (std::getline(in, line)) {
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::vector<double> v;
        const char * p = line.c_str() + sp + 1;
        char * end = nullptr;
        for (double x = std::strtod(p, &end); end != p; x = std::strtod(p, &end)) { v.push_back(x); p = end; }
        values_[line.substr(0, sp)] = std::move(v);
    }
}

bool SpeedStore::get(const std::string & name, size_t n, double * out) const {
    const auto it = values_.find(name);
    if (it == values_.end() || it->second.size() != n) return false;
    std::copy(it->second.begin(), it->second.end(), out);
    return true;
}

void SpeedStore::set(const std::string & name, std::vector<double> values) {
    values_[name] = std::move(values);
    dirty_ = true;
}

double SpeedStore::once(const std::string & name, const std::function<double()> & measure) {
    double v = 0.0;
    const bool had = get(name, 1, &v);
    if (had && std::isfinite(v) && v > 0.0) return v;
    v = measure();
    if ((std::isfinite(v) && v > 0.0) || !had) set(name, {v});
    return v;
}

void SpeedStore::save() noexcept {
    if (!dirty_) return;
    try {
        std::error_code ec;
        std::filesystem::create_directories(path_.parent_path(), ec);
        const auto tmp = path_.string() + ".tmp" + std::to_string(os::process_id());
        {
            std::ofstream out(tmp);
            out << machine_ << '\n';
            char buf[64];
            for (const auto & [name, v] : values_) {
                out << name;
                for (double x : v) { std::snprintf(buf, sizeof buf, " %a", x); out << buf; }
                out << '\n';
            }
            if (!out) return;
        }
        std::filesystem::rename(tmp, path_, ec);
        if (ec) std::filesystem::remove(tmp, ec);
        else dirty_ = false;
    } catch (...) {}
}

double measure_disk_gbps(const std::string & file, size_t expert_bytes) {
    constexpr size_t kPage = 4096, kExperts = 32;
    constexpr int kThreads = 8;
    const size_t raw_b = std::max(expert_bytes, kPage);
    if (raw_b > std::numeric_limits<size_t>::max() - (kPage - 1u)) return 0.0;
    const size_t block = (raw_b + kPage - 1u) / kPage * kPage;
    if (block > std::numeric_limits<size_t>::max() - kPage) return 0.0;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(file, ec) || ec) return 0.0;
    const uint64_t size = std::filesystem::file_size(file, ec);
    if (ec || size < block) return 0.0;
    const os::ReadFile in(file);
    if (!in.ok()) return 0.0;
    in.advise_random();
    const size_t blocks = size_t(std::min<uint64_t>(kExperts, size / block));
    const uint64_t stride = size / blocks / kPage * kPage;
    const int n_threads = int(std::min<size_t>(kThreads, blocks));
    // Pre-allocate aligned I/O buffers before spawning workers so worker threads cannot throw bad_alloc.
    std::vector<std::unique_ptr<char[]>> bufs;
    bufs.reserve(size_t(n_threads));
    try {
        for (int t = 0; t < n_threads; ++t) bufs.push_back(std::make_unique<char[]>(block + kPage));
    } catch (...) {
        return 0.0;
    }
    auto aligned_ptr = [&](int t) -> char * {
        char * raw = bufs[size_t(t)].get();
        return raw + (kPage - reinterpret_cast<uintptr_t>(raw) % kPage);
    };
#ifndef _WIN32
    // Initialize the lazy O_DIRECT fd once via a single 4 KiB read at the tail of the file before timing.
    {
        const uint64_t tail_off = (size - kPage) & ~uint64_t(kPage - 1u);
        (void) in.read_direct_at(aligned_ptr(0), kPage, tail_off);
    }
#endif
    std::atomic<size_t> next{0};
    std::atomic<int> done{0};
    std::atomic<bool> failed{false};
    std::mutex mu;
    std::condition_variable cv;
    int ready = 0;
    bool abort_start = false;
    std::chrono::steady_clock::time_point t0{};
    std::chrono::steady_clock::time_point t1{};
    std::vector<std::thread> readers;
    readers.reserve(size_t(n_threads));
    try {
        for (int t = 0; t < n_threads; ++t) {
            readers.emplace_back([&, t] {
                char * dst = aligned_ptr(t);
                // Fault physical pages before entering the start barrier so minor page faults are not timed.
                for (size_t p = 0; p < block; p += kPage) dst[p] = 0;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    if (++ready == n_threads) {
                        t0 = std::chrono::steady_clock::now();
                        cv.notify_all();
                    } else {
                        cv.wait(lk, [&] { return ready == n_threads || abort_start; });
                        if (abort_start) return;
                    }
                }
                for (size_t i = next++; i < blocks; i = next++) {
                    if (in.read_direct_at(dst, block, uint64_t(i) * stride) != int64_t(block)) failed = true;
                }
                if (done.fetch_add(1, std::memory_order_acq_rel) + 1 == n_threads) {
                    t1 = std::chrono::steady_clock::now();
                }
            });
        }
    } catch (...) {
        {
            std::lock_guard<std::mutex> lk(mu);
            abort_start = true;
        }
        cv.notify_all();
        for (auto & r : readers) if (r.joinable()) r.join();
        return 0.0;
    }
    for (auto & r : readers) r.join();
    const double s = std::chrono::duration<double>(t1 - t0).count();
    return failed || s <= 0.0 ? 0.0 : double(blocks * block) / 1e9 / s;
}

HostTierSpeeds host_tier_speeds(SpeedStore & store, HostTierCpuExec * cpu, const std::vector<HostTierCpuLayerDesc> & layers,
                                const std::vector<uint8_t> & eligible, const std::vector<size_t> & slot_bytes,
                                const std::string & model_file, const std::function<double()> & measure_pcie) {
    HostTierSpeeds s;
    s.cost.resize(layers.size());
    s.pcie_gbps = store.once("pcie", measure_pcie);
    const size_t expert_bytes = slot_bytes.empty() ? 0 : *std::max_element(slot_bytes.begin(), slot_bytes.end());
    if (!model_file.empty() && expert_bytes) {
        s.disk_gbps = store.once("disk_" + hash_name(std::filesystem::path(model_file).parent_path().string()),
                                 [&] { return measure_disk_gbps(model_file, expert_bytes); });
    }
    if (cpu) {
        s.ddr_gbps = store.once("ddr", [&] { return cpu->measure_ddr_gbps(); });
        double sum = 0.0;
        int n = 0;
        for (size_t l = 0; l < layers.size() && l < eligible.size(); ++l) {
            if (!eligible[l]) continue;
            ++s.eligible;
            const std::string name = class_name(layers[l]);
            double v[3] = {};
            if (!store.get(name, 3, v)) {
                const HostTierCpuTiming t = cpu->calibrate(layers[l]);
                v[0] = t.pass_ms; v[1] = t.tok_ms; v[2] = double(t.vec_width);
                store.set(name, {v[0], v[1], v[2]});
            }
            auto & t = s.cost[l];
            t.pass_ms = v[0]; t.tok_ms = v[1]; t.vec_width = int(v[2]);
            size_t eff_b = l < slot_bytes.size() ? slot_bytes[l] : 0u;
            if (layers[l].compact_sized && layers[l].compact_sized->experts_count() > 0) {
                const int ne = layers[l].compact_sized->experts_count();
                eff_b = layers[l].compact_sized->bytes(ne) / size_t(ne);
            }
            if (t.valid() && eff_b) { sum += double(eff_b) / (t.estimate_ms(1) * 1.0e6); ++n; }
        }
        s.cpu_gbps = n ? sum / n : 0.0;
        cpu->park();
    }
    store.save();
    return s;
}

}  // namespace tqllm
