#include "host_tier_speeds.hpp"

#include "os_file.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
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
    char name[256];
    std::snprintf(name, sizeof name, "class_%u_%u_%u_%u_%u_%08x_%zu_%zu_%zu_%zu_%zu_%zu", d.gate_type, d.up_type, d.down_type,
                  unsigned(d.activation), unsigned(d.down_col_major), clamp_bits, d.piece[0], d.piece[1], d.piece[2], d.piece[3],
                  d.piece[4], d.piece[5]);
    std::string s = name;
    if (d.ff > 0) s += "_f" + std::to_string(d.ff);
    if (d.widths.any())  // padded slots: the experts' widths count, not the slot size alone
        for (const auto & w : d.widths.up_down) s += '_' + std::to_string(w[0]) + '.' + std::to_string(w[1]);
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
    if (!get(name, 1, &v)) {
        v = measure();
        set(name, {v});
    }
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
    const size_t block = (std::max(expert_bytes, kPage) + kPage - 1) / kPage * kPage;
    std::error_code ec;
    const uint64_t size = std::filesystem::file_size(file, ec);
    if (ec || size < block) return 0.0;
    const os::ReadFile in(file);
    if (!in.ok()) return 0.0;
    const size_t blocks = size_t(std::min<uint64_t>(kExperts, size / block));
    const uint64_t stride = size / blocks / kPage * kPage;
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> readers;
    for (int t = 0; t < 8; ++t)
        readers.emplace_back([&] {
            const auto raw = std::make_unique<char[]>(block + kPage);
            char * dst = raw.get() + (kPage - reinterpret_cast<uintptr_t>(raw.get()) % kPage);
            for (size_t i = next++; i < blocks; i = next++)
                if (in.read_direct_at(dst, block, uint64_t(i) * stride) != int64_t(block)) failed = true;
        });
    for (auto & r : readers) r.join();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return failed || s <= 0.0 ? 0.0 : double(blocks * block) / 1e9 / s;
}

HostTierSpeeds host_tier_speeds(SpeedStore & store, HostTierCpuExec * cpu, const std::vector<HostTierCpuLayerDesc> & layers,
                                const std::vector<uint8_t> & eligible, const std::vector<size_t> & slot_bytes,
                                const std::string & model_file, const std::function<double()> & measure_pcie) {
    HostTierSpeeds s;
    s.cost.resize(layers.size());
    s.pcie_gbps = store.once("pcie", measure_pcie);
    const size_t expert_bytes = slot_bytes.empty() ? 0 : *std::max_element(slot_bytes.begin(), slot_bytes.end());
    if (!model_file.empty() && expert_bytes)
        s.disk_gbps = store.once("disk_" + hash_name(std::filesystem::path(model_file).parent_path().string()),
                                 [&] { return measure_disk_gbps(model_file, expert_bytes); });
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
            if (t.valid() && l < slot_bytes.size() && slot_bytes[l]) { sum += double(slot_bytes[l]) / (t.estimate_ms(1) * 1.0e6); ++n; }
        }
        s.cpu_gbps = n ? sum / n : 0.0;
        cpu->park();
    }
    store.save();
    return s;
}

}  // namespace tqllm
