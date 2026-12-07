#pragma once
// quant.cu split for build parallelism (AGENTS.md rule 12): the u4h-family kernel templates (quant_u4h.inc) and the
// shared device constants, included by quant.cu, quant_experts.cu, quant_i8.cu and quant_u4h_*.cu. Templates and
// device data only: a non-template kernel here would be compiled into every one of those files.
#include "quant_common.cuh"

namespace {

using namespace tqllm_cuda;

#include "quant_u4h.inc"
} // namespace

namespace tqllm_cuda {
// Per-shape row tiling for <= 8 columns (u4h_tune; bit-identical for every MT), one map per format, keyed by
// (rows, k * 2 + wide): one column (decode) and 2..8 columns (verify) are timed apart - the 8-column winner applied to
// one column ran MiniMax's 6144 x 6144 shared experts at ~150 GB/s instead of ~280 on a GB10.
template <int FMT>
inline std::map<std::pair<int, int>, int> & u4h_tuned() {  // inline: one map per format for every file
    static std::map<std::pair<int, int>, int> m;
    return m;
}

// Dense u4h-family matvec launcher: defined in quant_u4h_launch.cuh and instantiated once per (output type, format)
// in quant_u4h_{k,k6_iq3,iq2,iq4}.cu, so its ~20 kernels per format build in parallel.
template <class OUT, int FMT = 0, bool DT = false>
void u4h_launch(const uint8_t * w4, const __half2 * sm, const __half * xh, OUT * y, int rows, int k, int ncols,
                cudaStream_t s, int mt = -1, const uint32_t * rid = nullptr, int ldy = 0);

// the c_tiled_experts copy of the file that defines it (each file has its own __constant__); set_tiled_experts calls all
void quant_i8_set_tiled(int v);
} // namespace tqllm_cuda
