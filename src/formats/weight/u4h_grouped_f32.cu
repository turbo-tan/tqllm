#include "u4h_grouped_f32.hpp"

#include "quant_u4h.cuh"

#include <cstdint>
#include <limits>

namespace tqllm {
namespace {

bool check_grouped_f32(const Mat & w, int groups, int rows_per_group, const DeviceCaps & caps,
                       const __half * x, const float * y, const int * group_ids, bool require_ptrs, int & id_out) {
    if (!caps.mma_m16n8) return false;
    if (!w.p || !w.aux || !w.fmt) return false;
    if (require_ptrs && (!x || !y || !group_ids)) return false;
    if (w.fmt->basis() != Basis::Plain) return false;
    if (w.fmt->max_matvec_cols() < 1) return false;
    const int id = w.fmt->u4h_id();
    if (id != 6 && id != 7 && id != 15) return false;
    if (groups <= 0 || groups > 65535 || rows_per_group <= 0 || w.rows <= 0 || w.cols <= 0) return false;
    if ((w.cols % 256) != 0) return false;
    if (int64_t(groups) * int64_t(rows_per_group) != int64_t(w.rows)) return false;
    if (int64_t(groups) * int64_t(w.cols) > int64_t(std::numeric_limits<int>::max())) return false;
    const size_t expected_row = (id == 15) ? size_t(w.cols)
                              : (id == 7)  ? (size_t(w.cols) / 32 * 24)
                                           : (size_t(w.cols) / 32 * 20);
    const size_t expected_aux = (id == 15) ? (size_t(w.cols) / 16 * sizeof(__half))
                              : (id == 7)  ? (size_t(w.cols) / 256 * 20)
                                           : (size_t(w.cols) / 256 * 16);
    if (w.fmt->row_bytes(w.cols) != expected_row || w.fmt->aux_row_bytes(w.cols) != expected_aux) return false;
    const uintptr_t p_addr = reinterpret_cast<uintptr_t>(w.p);
    const uintptr_t aux_addr = reinterpret_cast<uintptr_t>(w.aux);
    if (id == 15) {
        if ((p_addr & 15u) != 0 || (aux_addr & 1u) != 0) return false;
    } else if (id == 7) {
        if ((p_addr & 7u) != 0 || (aux_addr & 3u) != 0) return false;
    } else {
        if ((p_addr & 3u) != 0 || (aux_addr & 15u) != 0) return false;
    }
    if (x && (reinterpret_cast<uintptr_t>(x) & 15u) != 0) return false;
    if (y && (reinterpret_cast<uintptr_t>(y) & 3u) != 0) return false;
    if (group_ids && (reinterpret_cast<uintptr_t>(group_ids) & 3u) != 0) return false;
    id_out = id;
    return true;
}

template <int FMT>
void launch_grouped_f32(const uint8_t * w, const __half2 * aux, const __half * x, float * y,
                        int groups, int rows_per_group, int cols, const int * group_ids, cudaStream_t s) {
    // Dedicated TU: quant_u4h.inc's TU-local c_tiled_experts stays 0, so grouped Q6_K/Q5_K
    // reads remain untiled regardless of set_tiled_experts().
    const dim3 grid(unsigned((int64_t(rows_per_group) + 15) / 16), unsigned(groups));
    if (cols <= 256) {
        u4h_matvec_k<1, float, 1, FMT, 0, true, 1, false, 2><<<grid, 64, 0, s>>>(
            w, aux, x, y, rows_per_group, cols, 1, nullptr, 0, group_ids, 1, true);
    } else if (cols <= 512) {
        u4h_matvec_k<1, float, 1, FMT, 0, true, 1, false, 4><<<grid, 128, 0, s>>>(
            w, aux, x, y, rows_per_group, cols, 1, nullptr, 0, group_ids, 1, true);
    } else {
        u4h_matvec_k<1, float, 1, FMT, 0, true, 1, false, 8><<<grid, 256, 0, s>>>(
            w, aux, x, y, rows_per_group, cols, 1, nullptr, 0, group_ids, 1, true);
    }
}

template <int FMT>
void launch_grouped_f32_dedup(const uint8_t * w, const __half2 * aux, const __half * x, float * y,
                              int groups, int rows_per_group, int cols, const int * dmap, cudaStream_t s) {
    const dim3 grid(unsigned((int64_t(rows_per_group) + 15) / 16),
                    unsigned(std::min(groups, tqllm_cuda::kDedupGridGroups)));
    if (cols <= 256) {
        u4h_matvec_k<tqllm_cuda::kDedupCols, float, 1, FMT, 0, true, 1, false, 2><<<grid, 64, 0, s>>>(
            w, aux, x, y, rows_per_group, cols, 0, nullptr, 0, dmap, 1, false, nullptr, nullptr, nullptr, groups);
    } else if (cols <= 512) {
        u4h_matvec_k<tqllm_cuda::kDedupCols, float, 1, FMT, 0, true, 1, false, 4><<<grid, 128, 0, s>>>(
            w, aux, x, y, rows_per_group, cols, 0, nullptr, 0, dmap, 1, false, nullptr, nullptr, nullptr, groups);
    } else {
        u4h_matvec_k<tqllm_cuda::kDedupCols, float, 1, FMT, 0, true, 1, false, 8><<<grid, 256, 0, s>>>(
            w, aux, x, y, rows_per_group, cols, 0, nullptr, 0, dmap, 1, false, nullptr, nullptr, nullptr, groups);
    }
}

}  // namespace

bool u4h_grouped_matvec_f32_can_run(const Mat & w, int groups, int rows_per_group,
                                    const DeviceCaps & caps,
                                    const __half * x, const float * y, const int * group_ids) {
    int id = -1;
    return check_grouped_f32(w, groups, rows_per_group, caps, x, y, group_ids, false, id);
}

bool u4h_grouped_matvec_f32_supported(const Mat & w, int groups, int rows_per_group,
                                      const __half * x, const float * y, const int * group_ids) {
    return u4h_grouped_matvec_f32_can_run(w, groups, rows_per_group, device_caps(), x, y, group_ids);
}

bool u4h_grouped_matvec_f32(const Mat & w, const __half * x, float * y,
                            int groups, int rows_per_group, const int * group_ids,
                            cudaStream_t s) {
    int id = -1;
    if (!check_grouped_f32(w, groups, rows_per_group, device_caps(), x, y, group_ids, true, id)) return false;
    const auto * w_ptr = static_cast<const uint8_t *>(w.p);
    const auto * aux_ptr = static_cast<const __half2 *>(w.aux);
    if (id == 6) launch_grouped_f32<6>(w_ptr, aux_ptr, x, y, groups, rows_per_group, w.cols, group_ids, s);
    else if (id == 7) launch_grouped_f32<7>(w_ptr, aux_ptr, x, y, groups, rows_per_group, w.cols, group_ids, s);
    else launch_grouped_f32<15>(w_ptr, aux_ptr, x, y, groups, rows_per_group, w.cols, group_ids, s);
    return true;
}

bool u4h_grouped_matvec_f32_dedup(const Mat & w, const __half * x, float * y,
                                  int groups, int rows_per_group, const int * dmap,
                                  cudaStream_t s) {
    int id = -1;
    if (!check_grouped_f32(w, groups, rows_per_group, device_caps(), x, y, dmap, true, id)) return false;
    const auto * w_ptr = static_cast<const uint8_t *>(w.p);
    const auto * aux_ptr = static_cast<const __half2 *>(w.aux);
    if (id == 6) launch_grouped_f32_dedup<6>(w_ptr, aux_ptr, x, y, groups, rows_per_group, w.cols, dmap, s);
    else if (id == 7) launch_grouped_f32_dedup<7>(w_ptr, aux_ptr, x, y, groups, rows_per_group, w.cols, dmap, s);
    else launch_grouped_f32_dedup<15>(w_ptr, aux_ptr, x, y, groups, rows_per_group, w.cols, dmap, s);
    return true;
}

}  // namespace tqllm
