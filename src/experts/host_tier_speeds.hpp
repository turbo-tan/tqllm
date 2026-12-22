#pragma once
// The speeds an engine divides its cold experts with, between the CPU lane and the GPU: PCIe, RAM, disk, and the CPU per kind
// of expert. The two sides round differently, so the split picks the output bits: a speed measured at each start, or during
// a prompt, made greedy text differ between restarts. Each speed is measured once per machine and stored; later starts use
// the stored value bit for bit. CUDA-free: tests/host_tier_cpu_exec.cpp.
#include "host_tier_cpu_exec.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace tqllm {

// One text file per machine: "name value..." lines, hex floats. Delete it to measure again (a new disk, CPU or kernel).
class SpeedStore {
public:
    SpeedStore(const std::filesystem::path & dir, const std::string & gpu, int cpu_threads);  // one file per GPU, CPU and thread count
    bool get(const std::string & name, size_t n, double * out) const;
    void set(const std::string & name, std::vector<double> values);
    double once(const std::string & name, const std::function<double()> & measure);  // the stored value, else measured and stored
    void save() noexcept;  // when something was measured

private:
    std::filesystem::path path_;
    std::string machine_;
    std::map<std::string, std::vector<double>> values_;
    bool dirty_ = false;
};

struct HostTierSpeeds {
    double pcie_gbps = 0.0, ddr_gbps = 0.0, disk_gbps = 0.0;
    double cpu_gbps = 0.0;                // mean over the eligible layers, for the log line
    std::vector<HostTierCpuTiming> cost;  // per layer; not valid() where the CPU lane does not serve it
    int eligible = 0;
};

// cpu null: only PCIe and the disk. model_file: any file that holds the experts.
HostTierSpeeds host_tier_speeds(SpeedStore & store, HostTierCpuExec * cpu, const std::vector<HostTierCpuLayerDesc> & layers,
                                const std::vector<uint8_t> & eligible, const std::vector<size_t> & slot_bytes,
                                const std::string & model_file, const std::function<double()> & measure_pcie);

// 32 experts' worth of bytes, spread over the file, read past the page cache by 8 threads. 0: the file cannot be read.
double measure_disk_gbps(const std::string & file, size_t expert_bytes);

}  // namespace tqllm
