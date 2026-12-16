#pragma once
// Untiled contiguous-slice grouped T=1 FP32 matvec for U4H-family Q5_K/Q6_K weights.
#include "device_caps.hpp"
#include "weight_format.hpp"

namespace tqllm {

// Pure capability/layout predicate (testable with synthetic DeviceCaps).
// True when `w` is an untiled row-contiguous U4H Q5_K/Q6_K matrix whose `groups` slices
// of `rows_per_group` rows can execute as one T=1 grouped FP32 matvec on `caps`.
// Non-null `x`, `y`, `group_ids` are also checked for kernel pointer alignment.
bool u4h_grouped_matvec_f32_can_run(const Mat & w, int groups, int rows_per_group,
                                    const DeviceCaps & caps,
                                    const __half * x = nullptr, const float * y = nullptr,
                                    const int * group_ids = nullptr);

// Current-device convenience wrapper around u4h_grouped_matvec_f32_can_run().
bool u4h_grouped_matvec_f32_supported(const Mat & w, int groups, int rows_per_group,
                                      const __half * x = nullptr, const float * y = nullptr,
                                      const int * group_ids = nullptr);

// Computes y[g * rows_per_group + r] = W[group_ids[g] * rows_per_group + r] . x[g * w.cols]
// for g in [0, groups) in one launch, bitwise identical to per-slice w.fmt->matvec_f32(..., 1, s).
// Uses TU-local untiled reads (independent of set_tiled_experts).
// Returns false without launching if format, geometry, alignment, or device capability is unsupported.
bool u4h_grouped_matvec_f32(const Mat & w, const __half * x, float * y,
                            int groups, int rows_per_group, const int * group_ids,
                            cudaStream_t s);

// Multi-token (1..kDedupCols) grouped FP32 matvec driven by a dedup map [groups][kDedupStride]:
// for each group g, reads W[dmap[0] * rows_per_group ..] once for nc = dmap[1] columns, reading
// x[dmap[2 + c] * w.cols] and writing y[dmap[2 + kDedupCols + c] * rows_per_group].
// Bitwise identical to per-slice w.fmt->matvec_f32(..., nc, s).
bool u4h_grouped_matvec_f32_dedup(const Mat & w, const __half * x, float * y,
                                  int groups, int rows_per_group, const int * dmap,
                                  cudaStream_t s);

}  // namespace tqllm
