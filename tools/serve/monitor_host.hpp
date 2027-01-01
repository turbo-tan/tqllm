#pragma once
#include "monitor.hpp"
#include <algorithm>
#include <fstream>
#include <sstream>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <charconv>
#include <dlfcn.h>
#include <filesystem>
#endif

namespace tqserve {
// GPU telemetry is optional and selected by PCI bus ID, never by an assumed device index.
// On Linux, each local GPU tries NVML first and independently falls back to standard PCI/DRM sysfs
// (gpu_busy_percent, mem_info_vram_*, hwmon temperature/power), so homogeneous NVIDIA, pure AMD ROCm,
// and hybrid CUDA+HIP splits on the same host all report per-GPU readings.
class MonitorHost {
public:
    struct DeviceTarget {
        std::string bus;
        std::string fallback_name;
    };
    explicit MonitorHost(std::vector<DeviceTarget> targets = {}, std::string primary_bus = {},
                         std::string fallback_name = {}
#if defined(__linux__)
                         , std::filesystem::path sysfs_root = "/sys/bus/pci/devices"
#endif
                         )
        : primary_bus_(canonical_pci_bus(primary_bus)), fallback_name_(std::move(fallback_name)) {
#if defined(__linux__)
        for (const auto & t : targets) {
            const std::string bus = canonical_pci_bus(t.bus);
            if (bus.empty()) continue;
            auto it = std::find_if(devices_.begin(), devices_.end(),
                                   [&](const DeviceEntry & e) { return e.bus == bus; });
            if (it == devices_.end()) {
                devices_.push_back({bus, t.fallback_name, nullptr, {}});
            } else if (it->fallback_name.empty() && !t.fallback_name.empty()) {
                it->fallback_name = t.fallback_name;
            }
        }
        if (devices_.empty()) return;
        const bool default_sysfs = (sysfs_root == "/sys/bus/pci/devices");
        int (*get_handle)(const char *, void **) = nullptr;
        if (default_sysfs) {
            library_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
            if (library_) {
                auto init = symbol<int(*)()>("nvmlInit_v2");
                get_handle = symbol<int(*)(const char *, void **)>("nvmlDeviceGetHandleByPciBusId_v2");
                initialized_ = init && init() == 0;
                if (!initialized_ || !get_handle) {
                    close_nvml();
                    get_handle = nullptr;
                }
            }
        }
        bool any_nvml = false;
        for (auto & entry : devices_) {
            if (get_handle) {
                void * dev = nullptr;
                if (get_handle(entry.bus.c_str(), &dev) == 0 && dev) {
                    entry.nvml_device = dev;
                    any_nvml = true;
                }
            }
            if (!entry.nvml_device) {
                entry.sysfs_dir = resolve_sysfs_dir(sysfs_root, entry.bus);
            }
        }
        if (!any_nvml) close_nvml();
#else
        (void)targets;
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
        if (!devices_.empty()) {
            auto get_name = symbol<int(*)(void *, char *, unsigned)>("nvmlDeviceGetName");
            struct Memory { unsigned long long total, free, used; };
            auto get_mem = symbol<int(*)(void *, Memory *)>("nvmlDeviceGetMemoryInfo");
            struct Utilization { unsigned gpu, memory; };
            auto get_util = symbol<int(*)(void *, Utilization *)>("nvmlDeviceGetUtilizationRates");
            auto get_temp = symbol<int(*)(void *, unsigned, unsigned *)>("nvmlDeviceGetTemperature");
            auto get_power = symbol<int(*)(void *, unsigned *)>("nvmlDeviceGetPowerUsage");
            h.gpus.reserve(devices_.size());
            for (const auto & entry : devices_) {
                if (!entry.nvml_device && entry.sysfs_dir.empty()) continue;
                Monitor::DeviceSample d;
                d.bus = entry.bus;
                if (entry.nvml_device) {
                    char name[96]{};
                    if (get_name && get_name(entry.nvml_device, name, sizeof(name)) == 0) d.device_name = name;
                    Memory m{};
                    if (get_mem && get_mem(entry.nvml_device, &m) == 0) {
                        d.gpu_used_bytes = double(m.used);
                        d.gpu_total_bytes = double(m.total);
                    }
                    Utilization u{};
                    if (get_util && get_util(entry.nvml_device, &u) == 0) d.gpu_percent = u.gpu;
                    unsigned v = 0;
                    if (get_temp && get_temp(entry.nvml_device, 0, &v) == 0) d.gpu_celsius = v;
                    if (get_power && get_power(entry.nvml_device, &v) == 0) d.gpu_watts = double(v) / 1000.0;
                } else {
                    sample_sysfs_dir(entry.sysfs_dir, d);
                }
                if (d.device_name.empty() && !entry.fallback_name.empty()) d.device_name = entry.fallback_name;
                if (!primary_bus_.empty() && entry.bus == primary_bus_) apply_sample(d, h);
                h.gpus.push_back(std::move(d));
            }
        }
#endif
        if (h.device_name.empty() && !fallback_name_.empty()) h.device_name = fallback_name_;
        return h;
    }
#if defined(__linux__)
    static bool sample_sysfs(const std::filesystem::path & root, const std::string & pci, Monitor::Hardware & h) {
        const std::filesystem::path dir = resolve_sysfs_dir(root, pci);
        if (dir.empty()) return false;
        Monitor::DeviceSample d;
        sample_sysfs_dir(dir, d);
        apply_sample(d, h);
        return true;
    }
#endif
private:
#if defined(__linux__)
    struct DeviceEntry {
        std::string bus;
        std::string fallback_name;
        void * nvml_device = nullptr;
        std::filesystem::path sysfs_dir;
    };
    static void apply_sample(const Monitor::DeviceSample & d, Monitor::Hardware & h) {
        if (!d.device_name.empty()) h.device_name = d.device_name;
        if (d.gpu_percent) h.gpu_percent = d.gpu_percent;
        if (d.gpu_used_bytes) h.gpu_used_bytes = d.gpu_used_bytes;
        if (d.gpu_total_bytes) h.gpu_total_bytes = d.gpu_total_bytes;
        if (d.gpu_celsius) h.gpu_celsius = d.gpu_celsius;
        if (d.gpu_watts) h.gpu_watts = d.gpu_watts;
    }
    void close_nvml() noexcept {
        if (initialized_) if (auto fn = symbol<int(*)()>("nvmlShutdown")) fn();
        if (library_) dlclose(library_);
        library_ = nullptr; initialized_ = false;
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
        return std::getline(f, line) ? trim_ascii(line) : std::string{};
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
    static void sample_sysfs_dir(const std::filesystem::path & dir, Monitor::DeviceSample & d) {
        if (const std::string prod = read_sysfs_text(dir / "product_name"); !prod.empty()) d.device_name = prod;
        uint64_t v = 0, used = 0, total = 0;
        if (read_sysfs_int(dir / "gpu_busy_percent", v) && v <= 100) d.gpu_percent = double(v);
        if (read_sysfs_int(dir / "mem_info_vram_used", used) &&
            read_sysfs_int(dir / "mem_info_vram_total", total) && total > 0 && used <= total) {
            d.gpu_used_bytes = double(used);
            d.gpu_total_bytes = double(total);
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
            if (read_sysfs_int(p, mc) && mc >= -100000 && mc <= 300000) d.gpu_celsius = double(mc) / 1000.0;
        };
        auto read_power = [&](const std::filesystem::path & p) {
            uint64_t uw = 0;
            if (read_sysfs_int(p, uw) && uw <= 10000000000ULL) d.gpu_watts = double(uw) / 1e6;
        };
        for (const auto & hd : hwmons) {
            if (!d.gpu_celsius) read_temp(hd / "temp1_input");
            if (!d.gpu_celsius) read_temp(hd / "temp2_input");
            if (!d.gpu_watts) read_power(hd / "power1_average");
            if (!d.gpu_watts) read_power(hd / "power1_input");
            if (d.gpu_celsius && d.gpu_watts) break;
        }
    }
    template<class T> T symbol(const char * name) { return library_ ? reinterpret_cast<T>(dlsym(library_, name)) : nullptr; }
    void * library_ = nullptr;
    std::vector<DeviceEntry> devices_;
    bool initialized_ = false;
    uint64_t previous_total_ = 0, previous_idle_ = 0;
#endif
    std::string primary_bus_;
    std::string fallback_name_;
};
} // namespace tqserve
