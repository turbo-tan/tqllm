#pragma once
// Pure device capability model (no CUDA headers): testable on the CPU and reused by device_caps.hpp.

namespace tqllm {

struct DeviceCaps {
    int cc = 0;               // major * 10 + minor (0: no device)
    int sm_count = 0;         // streaming multiprocessors (0: unknown / no device)
    // mma.sync m16n8k16 FP16 / BF16 and m16n8k32 INT8, cp.async, BF16 math: sm_80+. The matvec / GEMM / attention kernels
    // use these together, so this one flag routes a device to the native MMA kernels or to the SIMT (dp4a / HFMA2) ones.
    bool mma_m16n8 = false;
    bool ldmatrix = false;    // ldmatrix and mma m16n8k8: sm_75+ (no kernel uses them without the sm_80 shapes)
    bool dp4a = false;        // sm_61+
    bool bf16 = false;        // native BF16 math: sm_80+ on CUDA; enabled by backends with native BF16 hardware
    // Parallel fork/join side branches inside captured decode graphs (profitable on CUDA; disabled on backends
    // where per-branch graph fork/join signals cost more than the overlap they save).
    bool graph_side_branches = false;
};

constexpr DeviceCaps device_caps_of(int cc, int sm_count = 0) {
    DeviceCaps c{};
    c.cc = cc;
    c.sm_count = sm_count;
    c.mma_m16n8 = cc >= 80;
    c.ldmatrix = cc >= 75;
    c.dp4a = cc >= 61;
    c.bf16 = cc >= 80;
    c.graph_side_branches = cc > 0;
    return c;
}

// Row width IQ4_NL matrices need to stay 4-bit (IQ4L): the tensor-core kernels step 64 columns, the others 128. Other widths load
// as 8-bit rows. The loader and the memory plans both ask here.
constexpr int iq4nl_col_align(bool mma_m16n8) { return mma_m16n8 ? 64 : 128; }

}  // namespace tqllm
