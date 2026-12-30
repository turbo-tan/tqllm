#pragma once
#include "monitor.hpp"
#include <fstream>
#include <sstream>
#include <utility>
#if defined(__linux__)
#include <algorithm>
#include <cctype>
#include <charconv>
#include <dlfcn.h>
#include <filesystem>
#endif

namespace tqserve {
// GPU telemetry is optional and selected by PCI bus ID, never by an assumed device index.
// On Linux, tries NVML first and falls back to standard PCI/DRM sysfs (gpu_busy_percent,
// mem_info_vram_*, hwmon temperature/power).
class MonitorHost {
public:
    explicit MonitorHost(const std::string & pci, std::string fallback_name = {})
        : fallback_name_(std::move(fallback_name)) {
#if defined(__linux__)
        const std::string trimmed = trim(pci);
        if (trimmed.empty()) return;
        library_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (library_) {
            auto init = symbol<int(*)()>("nvmlInit_v2");
            auto handle = symbol<int(*)(const char *, void **)>("nvmlDeviceGetHandleByPciBusId_v2");
            initialized_ = init && init() == 0;
            if (initialized_ && handle && handle(trimmed.c_str(), &device_) != 0) device_ = nullptr;
            if (!device_) close_nvml();
        }
        if (!device_) sysfs_dir_ = resolve_sysfs_dir("/sys/bus/pci/devices", trimmed);
#else
        (void)pci;
#endif
    }
    ~MonitorHost() {
#if defined(__linux__)
        close_nvml();
#endif
    }
    MonitorHost(const MonitorHost &) = delete;
    MonitorHost & operator=(const MonitorHost &) = delete;
    Monitor::Hardware sample() {
        Monitor::Hardware h;
#if defined(__linux__)
        std::ifstream stat("/proc/stat");
        std::string label; uint64_t value, total = 0, idle = 0;
        std::string line;
        if (std::getline(stat, line)) {
            std::istringstream row(line); row >> label;
            for (int i = 0; i < 8 && row >> value; ++i) { total += value; if (i == 3 || i == 4) idle += value; }
            if (previous_total_ && total > previous_total_ && idle >= previous_idle_)
                h.cpu_percent = 100.0 * (1.0 - double(idle - previous_idle_) / double(total - previous_total_));
            previous_total_ = total; previous_idle_ = idle;
        }
        std::ifstream mem("/proc/meminfo");
        uint64_t available = 0, ram = 0; bool has_available = false;
        while (std::getline(mem, line)) {
            std::istringstream row(line); row >> label >> value;
            if (label == "MemTotal:") ram = value;
            if (label == "MemAvailable:") { available = value; has_available = true; }
        }
        if (ram && has_available && available <= ram) { h.ram_total_bytes = double(ram) * 1024; h.ram_used_bytes = double(ram - available) * 1024; }
        if (device_) {
            char name[96]{};
            if (auto fn = symbol<int(*)(void *, char *, unsigned)>("nvmlDeviceGetName"))
                if (fn(device_, name, sizeof(name)) == 0) h.device_name = name;
            struct Memory { unsigned long long total, free, used; } m{};
            if (auto fn = symbol<int(*)(void *, Memory *)>("nvmlDeviceGetMemoryInfo"))
                if (fn(device_, &m) == 0) { h.gpu_used_bytes = double(m.used); h.gpu_total_bytes = double(m.total); }
            struct Utilization { unsigned gpu, memory; } u{};
            if (auto fn = symbol<int(*)(void *, Utilization *)>("nvmlDeviceGetUtilizationRates"))
                if (fn(device_, &u) == 0) h.gpu_percent = u.gpu;
            unsigned v;
            if (auto fn = symbol<int(*)(void *, unsigned, unsigned *)>("nvmlDeviceGetTemperature"))
                if (fn(device_, 0, &v) == 0) h.gpu_celsius = v;
            if (auto fn = symbol<int(*)(void *, unsigned *)>("nvmlDeviceGetPowerUsage"))
                if (fn(device_, &v) == 0) h.gpu_watts = double(v) / 1000;
        } else if (!sysfs_dir_.empty()) {
            sample_sysfs_dir(sysfs_dir_, h);
        }
#endif
        if (h.device_name.empty() && !fallback_name_.empty()) h.device_name = fallback_name_;
        return h;
    }
#if defined(__linux__)
    static bool sample_sysfs(const std::filesystem::path & root, const std::string & pci, Monitor::Hardware & h) {
        const std::filesystem::path dir = resolve_sysfs_dir(root, pci);
        if (dir.empty()) return false;
        sample_sysfs_dir(dir, h);
        return true;
    }
#endif
private:
#if defined(__linux__)
    void close_nvml() noexcept {
        if (initialized_) if (auto fn = symbol<int(*)()>("nvmlShutdown")) fn();
        if (library_) dlclose(library_);
        library_ = nullptr; device_ = nullptr; initialized_ = false;
    }
    static std::string trim(const std::string & raw) {
        size_t a = 0, b = raw.size();
        while (a < b && std::isspace(static_cast<unsigned char>(raw[a]))) ++a;
        while (b > a && std::isspace(static_cast<unsigned char>(raw[b - 1]))) --b;
        return raw.substr(a, b - a);
    }
    static std::string normalize_pci_bus_id(const std::string & raw) {
        const std::string s = trim(raw);
        if (s.size() < 12 || s.size() > 16) return {};
        const size_t d = s.size() - 8;
        if (s[d] != ':' || s[d + 3] != ':' || s[d + 6] != '.') return {};
        std::string out = s;
        for (size_t i = 0; i < out.size(); ++i) {
            if (i == d || i == d + 3 || i == d + 6) continue;
            if (!std::isxdigit(static_cast<unsigned char>(out[i]))) return {};
            out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(out[i])));
        }
        size_t lead = 0;
        while (d - lead > 4 && out[lead] == '0') ++lead;
        if (lead) out.erase(0, lead);
        return out;
    }
    static std::filesystem::path resolve_sysfs_dir(const std::filesystem::path & root, const std::string & pci) {
        const std::string norm = normalize_pci_bus_id(pci);
        if (norm.empty() || root.empty()) return {};
        std::filesystem::path candidate = root / norm;
        std::error_code ec;
        return std::filesystem::is_directory(candidate, ec) ? candidate : std::filesystem::path{};
    }
    static std::string read_sysfs_text(const std::filesystem::path & p) {
        std::ifstream f(p);
        std::string line;
        return std::getline(f, line) ? trim(line) : std::string{};
    }
    template<class T>
    static bool read_sysfs_int(const std::filesystem::path & p, T & out) {
        const std::string text = read_sysfs_text(p);
        if (text.empty()) return false;
        T v{};
        const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), v);
        if (ec != std::errc{} || ptr != text.data() + text.size()) return false;
        out = v;
        return true;
    }
    static void sample_sysfs_dir(const std::filesystem::path & dir, Monitor::Hardware & h) {
        if (const std::string prod = read_sysfs_text(dir / "product_name"); !prod.empty()) h.device_name = prod;
        uint64_t v = 0, used = 0, total = 0;
        if (read_sysfs_int(dir / "gpu_busy_percent", v) && v <= 100) h.gpu_percent = double(v);
        if (read_sysfs_int(dir / "mem_info_vram_used", used) &&
            read_sysfs_int(dir / "mem_info_vram_total", total) && total > 0 && used <= total) {
            h.gpu_used_bytes = double(used);
            h.gpu_total_bytes = double(total);
        }
        std::error_code ec;
        std::vector<std::filesystem::path> hwmons;
        for (std::filesystem::directory_iterator it(dir / "hwmon", ec), end; !ec && it != end; it.increment(ec)) {
            const std::filesystem::path p = it->path();
            std::error_code entry_ec;
            if (p.filename().string().rfind("hwmon", 0) == 0 && it->is_directory(entry_ec)) hwmons.push_back(p);
        }
        auto hwmon_key = [](const std::filesystem::path & p) {
            const std::string fn = p.filename().string();
            uint64_t idx = ~uint64_t(0);
            const char * s = fn.data() + 5;
            const auto [ptr, e] = std::from_chars(s, fn.data() + fn.size(), idx);
            return std::pair<bool, uint64_t>{e == std::errc{} && ptr == fn.data() + fn.size(), idx};
        };
        std::sort(hwmons.begin(), hwmons.end(), [&](const auto & a, const auto & b) {
            const auto ka = hwmon_key(a), kb = hwmon_key(b);
            if (ka.first != kb.first) return ka.first;
            if (ka.first && ka.second != kb.second) return ka.second < kb.second;
            return a < b;
        });
        auto read_temp = [&](const std::filesystem::path & p) {
            int64_t mc = 0;
            if (read_sysfs_int(p, mc) && mc >= -100000 && mc <= 300000) h.gpu_celsius = double(mc) / 1000.0;
        };
        auto read_power = [&](const std::filesystem::path & p) {
            uint64_t uw = 0;
            if (read_sysfs_int(p, uw) && uw <= 10000000000ULL) h.gpu_watts = double(uw) / 1e6;
        };
        for (const auto & hd : hwmons) {
            if (!h.gpu_celsius) read_temp(hd / "temp1_input");
            if (!h.gpu_celsius) read_temp(hd / "temp2_input");
            if (!h.gpu_watts) read_power(hd / "power1_average");
            if (!h.gpu_watts) read_power(hd / "power1_input");
            if (h.gpu_celsius && h.gpu_watts) break;
        }
    }
    template<class T> T symbol(const char * name) { return reinterpret_cast<T>(dlsym(library_, name)); }
    void * library_ = nullptr, * device_ = nullptr;
    bool initialized_ = false;
    uint64_t previous_total_ = 0, previous_idle_ = 0;
    std::filesystem::path sysfs_dir_;
#endif
    std::string fallback_name_;
};
} // namespace tqserve
