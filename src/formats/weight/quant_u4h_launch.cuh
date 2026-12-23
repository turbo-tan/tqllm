#pragma once
// u4h_launch (declared in quant_u4h.cuh): included only by the quant_u4h_*.cu files that instantiate it.
#include "quant_u4h.cuh"

namespace tqllm_cuda {
template <int FmtKey>
inline int u4h_tuned_lookup(int rows, int k, int ncols) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); dev = 0; }
    const int k2 = k * 2 + (ncols > 1 ? 1 : 0);
    struct TlTuneEnt { int dev, rows, k2, mt; };
    struct TlTuneCache { uint64_t gen; TlTuneEnt ent[64]; };
    thread_local TlTuneCache tl{};  // zero-initialized (.tbss); gen==0 != u4h_tuned_gen() initializes dev=-1 on first use
    const uint64_t gen = u4h_tuned_gen().load(std::memory_order_acquire);
    if (tl.gen != gen) {
        for (auto & e : tl.ent) e.dev = -1;
        tl.gen = gen;
    }
    uint32_t h = (uint32_t(dev) * 2654435761u) ^ (uint32_t(rows) * 2246822519u) ^ (uint32_t(k2) * 3266489917u);
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    auto & slot = tl.ent[h & 63u];
    if (slot.dev == dev && slot.rows == rows && slot.k2 == k2) return slot.mt;
    std::lock_guard<std::mutex> lk(u4h_tuned_mutex());
    auto & tm = u4h_tuned<FmtKey>();
    const auto it = tm.find({dev, rows, k2});
    const int mt = it == tm.end() ? 1 : it->second;
    slot = {dev, rows, k2, mt};
    return mt;
}

template <class OUT, int FMT, bool DT>
void u4h_launch(const uint8_t * w4, const __half2 * sm, const __half * xh, OUT * y, int rows, int k, int ncols,
                cudaStream_t s, int mt, const uint32_t * rid, int ldy) {
    if (!tqllm::has_mma_m16n8()) {  // Volta: SIMT dp4a kernels (volta_gemv.hpp), no tiled layout there (tile_dense)
        if (DT) throw std::invalid_argument("u4h_matvec: tiled dense matrices have no SIMT kernel");
        volta::kq_gemv(FMT, w4, sm, xh, y, rows, k, ncols, s, ldy, rid);
        return;
    }
    if (k % 64) throw std::invalid_argument("u4h_matvec: k must be a multiple of 64");
    // a short matrix with more than 8 columns: one CTA per (16 rows, 8 columns) instead of all column tiles in one CTA, so
    // the grid fills the GPU (320 rows x 24 columns: 20 -> 60 CTAs on a 48-SM GB10). Same bits per column (test u4h_columns).
    if (ncols > 8 && ncols <= 64 && (rows + 15) / 16 < 96) {
        u4h_matvec_k<8, OUT, 1, FMT, 0, false, 1, DT><<<dim3((rows + 15) / 16, (ncols + 7) / 8), 256, 0, s>>>(w4, sm, xh, y, rows, k, ncols, rid, ldy);
        return;
    }
    if (mt < 0 && ncols <= 8) {
        mt = u4h_tuned_lookup<FMT + (DT ? 64 : 0)>(rows, k, ncols);
    }
    if (mt >= 11 && u4h_force_nw8().load(std::memory_order_relaxed)) {
        mt = (mt == 12 ? 2 : 1);
    }
    if (ncols <= 8 && mt == 11) {  // NW=4, MT=1 (non-exact: better SM occupancy on 2048/4096 rows)
        u4h_matvec_k<8, OUT, 1, FMT, 0, false, 1, DT, 4><<<(rows + 15) / 16, 128, 0, s>>>(w4, sm, xh, y, rows, k, ncols, rid, ldy);
        return;
    }
    if (ncols <= 8 && mt == 12) {  // NW=4, MT=2 (non-exact)
        u4h_matvec_k<8, OUT, 2, FMT, 0, false, 1, DT, 4><<<(rows + 31) / 32, 128, 0, s>>>(w4, sm, xh, y, rows, k, ncols, rid, ldy);
        return;
    }
    if (ncols <= 8 && mt == 5) {  // MT 1 with prefetch
        u4h_matvec_k<8, OUT, 1, FMT, 1, false, 1, DT><<<(rows + 15) / 16, 256, 0, s>>>(w4, sm, xh, y, rows, k, ncols, rid, ldy);
        return;
    }
    if (ncols <= 8 && mt > 1) {
        if (mt >= 4) u4h_matvec_k<8, OUT, 4, FMT, 0, false, 1, DT><<<(rows + 63) / 64, 256, 0, s>>>(w4, sm, xh, y, rows, k, ncols, rid, ldy);
        else u4h_matvec_k<8, OUT, 2, FMT, 0, false, 1, DT><<<(rows + 31) / 32, 256, 0, s>>>(w4, sm, xh, y, rows, k, ncols, rid, ldy);
        return;
    }
    const int grid = (rows + 15) / 16;
    // Short k (<= 256 -> 2 warps, <= 512 -> 4 warps) avoids idle warps across all u4h formats.
    if (ncols <= 8 && k <= 512) {
        if (ncols == 1) {
            if (k <= 256) u4h_matvec_k<1, OUT, 1, FMT, 0, false, 1, DT, 2><<<grid, 64, 0, s>>>(w4, sm, xh, y, rows, k, 1, rid, ldy);
            else u4h_matvec_k<1, OUT, 1, FMT, 0, false, 1, DT, 4><<<grid, 128, 0, s>>>(w4, sm, xh, y, rows, k, 1, rid, ldy);
        } else {
            if (k <= 256) u4h_matvec_k<8, OUT, 1, FMT, 0, false, 1, DT, 2><<<grid, 64, 0, s>>>(w4, sm, xh, y, rows, k, ncols, rid, ldy);
            else u4h_matvec_k<8, OUT, 1, FMT, 0, false, 1, DT, 4><<<grid, 128, 0, s>>>(w4, sm, xh, y, rows, k, ncols, rid, ldy);
        }
        return;
    }
    auto run1 = [&](auto tag) {
        constexpr int C = decltype(tag)::value;
        if constexpr (C >= 2) tqllm_dev::prefer_l1(reinterpret_cast<const void *>(u4h_matvec_k<C, OUT, 1, FMT, 0, false, 1, DT>), 256);
        u4h_matvec_k<C, OUT, 1, FMT, 0, false, 1, DT><<<grid, 256, 0, s>>>(w4, sm, xh, y, rows, k, ncols, rid, ldy);
    };
    switch (ncols) {
        case 1: run1(std::integral_constant<int, 1>{}); break;
        case 2: run1(std::integral_constant<int, 2>{}); break;
        case 3: run1(std::integral_constant<int, 3>{}); break;
        case 4: run1(std::integral_constant<int, 4>{}); break;
        case 5: run1(std::integral_constant<int, 5>{}); break;
        case 6: run1(std::integral_constant<int, 6>{}); break;
        case 7: run1(std::integral_constant<int, 7>{}); break;
        case 8: run1(std::integral_constant<int, 8>{}); break;
        default:
            if (ncols > 8 && ncols <= 16) {
                // 9..16 columns: shared activation loads pay off (3090: head 248320 x 5120 MT 1 / 2 / 4 = 1478 / 1156 /
                // 982 us, 5120 x 17408 116 / 81 / 93 us; 8192x2048 DT NW=4 MT=2 beats NW=8 on K5T/I8HT)
                if (mt < 0) mt = rows >= 65536 ? 4 : (rows >= 4096 ? 2 : 1);
                if constexpr (DT && (FMT == 6 || FMT == 15)) {
                    if (mt == 2 && rows >= 8192 && !u4h_force_nw8().load(std::memory_order_relaxed)) {
                        tqllm_dev::prefer_l1(reinterpret_cast<const void *>(u4h_matvec_k<16, OUT, 2, FMT, 0, false, 1, DT, 4>), 128);
                        u4h_matvec_k<16, OUT, 2, FMT, 0, false, 1, DT, 4><<<(rows + 31) / 32, 128, 0, s>>>(w4, sm, xh, y, rows, k, ncols, rid, ldy);
                        return;
                    }
                }
                if (mt >= 4) tqllm_dev::prefer_l1(reinterpret_cast<const void *>(u4h_matvec_k<16, OUT, 4, FMT, 0, false, 1, DT>), 256);
                else if (mt == 2) tqllm_dev::prefer_l1(reinterpret_cast<const void *>(u4h_matvec_k<16, OUT, 2, FMT, 0, false, 1, DT>), 256);
                if (mt >= 4) u4h_matvec_k<16, OUT, 4, FMT, 0, false, 1, DT><<<(rows + 63) / 64, 256, 0, s>>>(w4, sm, xh, y, rows, k, ncols, rid, ldy);
                else if (mt == 2) u4h_matvec_k<16, OUT, 2, FMT, 0, false, 1, DT><<<(rows + 31) / 32, 256, 0, s>>>(w4, sm, xh, y, rows, k, ncols, rid, ldy);
                else u4h_matvec_k<16, OUT, 1, FMT, 0, false, 1, DT><<<grid, 256, 0, s>>>(w4, sm, xh, y, rows, k, ncols, rid, ldy);
            }
            else if (ncols > 16 && ncols <= 24) u4h_matvec_k<24, OUT, 1, FMT, 0, false, 1, DT><<<grid, 256, 0, s>>>(w4, sm, xh, y, rows, k, ncols, rid, ldy);
            // 25-32 columns (np 8 x 4-row blocks): two row tiles per block from 2048 rows halve the activation re-reads
            // (GB10 IQ4_XS 2560 -> 10240 133 -> 108 us, 12288 rows 164 -> 125); short matrices keep one (640 rows 12 -> 16)
            else if (ncols > 24 && ncols <= 32 && rows >= 4096) u4h_matvec_k<32, OUT, 2, FMT, 0, false, 1, DT><<<(rows + 31) / 32, 256, 0, s>>>(w4, sm, xh, y, rows, k, ncols, rid, ldy);
            else if (ncols > 24 && ncols <= 32) u4h_matvec_k<32, OUT, 1, FMT, 0, false, 1, DT><<<grid, 256, 0, s>>>(w4, sm, xh, y, rows, k, ncols, rid, ldy);
            // 33-64 columns (np 16 x 3-4 rows): two 32-column blocks per row block, side by side in the grid, so the weight rows
            // come from DRAM once instead of once per 32-column launch
            else if constexpr (FMT == 16 && DT) {
                if (ncols > 32 && ncols <= 64) {
                    u4h_matvec_k<64, OUT, 1, FMT, 0, false, 1, DT><<<grid, 256, 0, s>>>(w4, sm, xh, y, rows, k, ncols, rid, ldy);
                } else if (ncols > 64 && ncols <= 128) {
                    u4h_matvec_k<64, OUT, 1, FMT, 0, false, 2, DT><<<grid * 2, 256, 0, s>>>(w4, sm, xh, y, rows, k, ncols, rid, ldy);
                } else {
                    const int64_t ld = ldy ? ldy : rows;
                    for (int c0 = 0; c0 < ncols; c0 += 128)
                        u4h_launch<OUT, FMT, DT>(w4, sm, xh + int64_t(c0) * k, y + int64_t(c0) * ld, rows, k,
                                                 std::min(128, ncols - c0), s, mt, rid, int(ld));
                }
            }
            else if (ncols > 32 && ncols <= 64 && rows >= 4096) u4h_matvec_k<32, OUT, 2, FMT, 0, false, 2, DT><<<(rows + 31) / 32 * 2, 256, 0, s>>>(w4, sm, xh, y, rows, k, ncols, rid, ldy);
            else if (ncols > 32 && ncols <= 64) u4h_matvec_k<32, OUT, 1, FMT, 0, false, 2, DT><<<grid * 2, 256, 0, s>>>(w4, sm, xh, y, rows, k, ncols, rid, ldy);
            else {
                const int64_t ld = ldy ? ldy : rows;
                for (int c0 = 0; c0 < ncols; c0 += 64)
                    u4h_launch<OUT, FMT, DT>(w4, sm, xh + int64_t(c0) * k, y + int64_t(c0) * ld, rows, k,
                                             std::min(64, ncols - c0), s, mt, rid, int(ld));
            }
    }
}

#define TQ_U4H_LAUNCH(OUT, FMT, DT) \
    template void u4h_launch<OUT, FMT, DT>(const uint8_t *, const __half2 *, const __half *, OUT *, int, int, int, cudaStream_t, int, \
                                           const uint32_t *, int)
#define TQ_U4H_BOTH(FMT) TQ_U4H_LAUNCH(float, FMT, false); TQ_U4H_LAUNCH(__nv_bfloat16, FMT, false)
} // namespace tqllm_cuda
