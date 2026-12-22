#include "quant_u4h.cuh"  // split from quant.cu: grouped expert matvec / GEMM and the decode dedup kernels
#include "debug.hpp"
#include <array>
#include <atomic>
#include <cstdlib>
#include <map>
#include <mutex>

namespace {
#include "quant_u4h_dedup.inc"

// one thread per 32-weight block of one expert: the block moves to its tile_expert_rows position
__global__ void tile_rows_k(const char * src, char * dst, int rows, int nb, int bpb, int count, size_t stride) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x, per = int64_t(rows) * nb;
    if (i >= per * count) return;
    const int64_t e = i / per, j = i % per;
    const int r = int(j / nb), s = int(j % nb);
    const int64_t to = (((int64_t(r >> 4) * (nb >> 2) + (s >> 2)) * 16 + (r & 15)) * 4 + (s & 3)) * bpb;
    const char * a = src + size_t(e) * stride + j * bpb;
    char * b = dst + size_t(e) * stride + to;
    for (int q = 0; q < bpb; ++q) b[q] = a[q];
}
} // namespace

namespace tqllm_cuda {
struct ExpMvKey {
    int fmt, rows, cols;
    bool operator<(const ExpMvKey & o) const {
        return fmt != o.fmt ? fmt < o.fmt : rows != o.rows ? rows < o.rows : cols < o.cols;
    }
};
static std::map<ExpMvKey, int> g_exp_mv_mode;

template <int F>
static void launch_expert_mv_mode(int mode, const uint8_t * w, const __half2 * scales, const __half * x,
                                  __nv_bfloat16 * y, int rows, int cols, const int * ids, int n, int topk,
                                  bool per_expert_input, cudaStream_t stream) {
    const unsigned gy = unsigned(n * topk);
    if (cols <= 256) {
        u4h_matvec_k<1, __nv_bfloat16, 1, F, 0, true, 1, false, 2><<<dim3(unsigned((rows + 15) / 16), gy), 64, 0, stream>>>(
            w, scales, x, y, rows, cols, 1, nullptr, 0, ids, topk, per_expert_input);
    } else if (cols <= 512) {
        u4h_matvec_k<1, __nv_bfloat16, 1, F, 0, true, 1, false, 4><<<dim3(unsigned((rows + 15) / 16), gy), 128, 0, stream>>>(
            w, scales, x, y, rows, cols, 1, nullptr, 0, ids, topk, per_expert_input);
    } else if (mode == 5) {
        u4h_matvec_k<1, __nv_bfloat16, 1, F, 1, true, 1, false, 8><<<dim3(unsigned((rows + 15) / 16), gy), 256, 0, stream>>>(
            w, scales, x, y, rows, cols, 1, nullptr, 0, ids, topk, per_expert_input);
    } else if (mode == 2) {
        u4h_matvec_k<1, __nv_bfloat16, 2, F, 0, true, 1, false, 8><<<dim3(unsigned((rows + 31) / 32), gy), 256, 0, stream>>>(
            w, scales, x, y, rows, cols, 1, nullptr, 0, ids, topk, per_expert_input);
    } else if (mode == 4) {
        u4h_matvec_k<1, __nv_bfloat16, 4, F, 0, true, 1, false, 8><<<dim3(unsigned((rows + 63) / 64), gy), 256, 0, stream>>>(
            w, scales, x, y, rows, cols, 1, nullptr, 0, ids, topk, per_expert_input);
    } else {
        u4h_matvec_k<1, __nv_bfloat16, 1, F, 0, true, 1, false, 8><<<dim3(unsigned((rows + 15) / 16), gy), 256, 0, stream>>>(
            w, scales, x, y, rows, cols, 1, nullptr, 0, ids, topk, per_expert_input);
    }
}

// Opt-in row tiles per CTA for k_expert_matvec / k_expert_matvec2 (default 1: non-DS41 engines unchanged).
static std::mutex g_dispatch_mu;
static std::atomic<int> g_expert_mt[32]{};
static int g_expert_mt_refs[32] = {};
static int g_dev_tiled_refs[64][2] = {}; // per-device owners for c_tiled_experts and host dispatch
static bool g_dev_tiled_base[64] = {};  // per-device value before the first ref-counted owner on that device acquired
static std::array<std::atomic<bool>, 64> g_dev_tiled_experts{};
static int current_cuda_dev() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
    return dev;
}
static int expert_mt(int fmt) { return (fmt >= 0 && fmt < 32 && g_expert_mt[fmt].load(std::memory_order_relaxed) == 2) ? 2 : 1; }
void set_expert_mt(int fmt, int mt) {
    if (fmt < 0 || fmt >= 32) return;
    if (mt != 0 && mt != 1 && mt != 2) throw std::invalid_argument("set_expert_mt: mt must be 0, 1, or 2");
    std::lock_guard<std::mutex> lk(g_dispatch_mu);
    g_expert_mt[fmt].store(mt, std::memory_order_release);
}
int get_expert_mt(int fmt) {
    if (fmt < 0 || fmt >= 32) return 0;
    return g_expert_mt[fmt].load(std::memory_order_acquire);
}
void acquire_expert_mt(int fmt, int mt) {
    if (fmt < 0 || fmt >= 32) return;
    if (mt != 2) throw std::invalid_argument("acquire_expert_mt: only mt == 2 is ref-counted");
    std::lock_guard<std::mutex> lk(g_dispatch_mu);
    ++g_expert_mt_refs[fmt];
    g_expert_mt[fmt].store(2, std::memory_order_release);
}
void release_expert_mt(int fmt, int mt) noexcept {
    if (fmt < 0 || fmt >= 32 || mt != 2) return;
    std::lock_guard<std::mutex> lk(g_dispatch_mu);
    if (g_expert_mt_refs[fmt] > 0 && --g_expert_mt_refs[fmt] == 0) g_expert_mt[fmt].store(0, std::memory_order_release);
}

static std::atomic<int> g_nc_exp_mt{-1};
void set_nc_exp_mt_mode(int mode) {
    g_nc_exp_mt.store(mode > 0 ? mode : 0, std::memory_order_relaxed);
}
int nc_exp_mt_mode() {
    int m = g_nc_exp_mt.load(std::memory_order_relaxed);
    if (m < 0) {
        const int v = tqllm::debug_int("nc_exp_mt");
        m = (v >= 1 && v <= 4) ? v : 0;
        g_nc_exp_mt.store(m, std::memory_order_relaxed);
    }
    return m;
}

// host copy of per-device c_tiled_experts (defined early so k_expert_matvec / k_expert_matvec2 can forward it)
static bool current_dev_tiled_experts() {
    return g_dev_tiled_experts[size_t(current_cuda_dev())].load(std::memory_order_acquire);
}
void k_expert_matvec(int fmt, const uint8_t * w, const void * aux, const __half * x,
                     __nv_bfloat16 * y, int rows, int cols, const int * ids, int n, int topk,
                     bool per_expert_input, cudaStream_t stream) {
    if (!tqllm::has_mma_m16n8() && volta::ex_supported(fmt))
        return volta::ex_matvec(fmt, w, aux, nullptr, nullptr, x, y, nullptr, rows, cols, ids, n * topk, topk, per_expert_input, false, stream);
    tqllm::require_mma("k_expert_matvec");
    if (!w || !aux || !x || !y || !ids || rows <= 0 || cols <= 0 ||
        cols % (fmt == 14 || fmt == 16 ? 128 : fmt == 15 || fmt == 18 || fmt == 19 || fmt == 20 || fmt == 0 ? 64 : 256) || n <= 0 || topk <= 0 || int64_t(n) * topk > 65535)
        throw std::invalid_argument("k_expert_matvec: invalid shape");
    if (n <= 8 && expert_mt(fmt) == 2 &&
        k_iq_vec_matvec(fmt, w, aux, x, y, rows, cols, ids, n, topk, per_expert_input, current_dev_tiled_experts(), stream))
        return;
    const auto * scales = static_cast<const __half2 *>(aux);
    const int nc_mt = (fmt == 5 || fmt == 12) ? nc_exp_mt_mode() : 0;
    if (nc_mt > 0 && (rows % 32) == 0) {
        if (cols == 768) {
            const dim3 grid2(unsigned(rows / 32), unsigned(n * topk));
            if (nc_mt == 1 || nc_mt == 2) {
                if (fmt == 5)
                    u4h_matvec_k<1, __nv_bfloat16, 2, 5, 0, true, 1, false, 6><<<grid2, 192, 0, stream>>>(
                        w, scales, x, y, rows, cols, 1, nullptr, 0, ids, topk, per_expert_input);
                else
                    u4h_matvec_k<1, __nv_bfloat16, 2, 12, 0, true, 1, false, 6><<<grid2, 192, 0, stream>>>(
                        w, scales, x, y, rows, cols, 1, nullptr, 0, ids, topk, per_expert_input);
                return;
            }
            if (fmt == 5)
                u4h_matvec_k<1, __nv_bfloat16, 2, 5, 0, true, 1, false, 8><<<grid2, 256, 0, stream>>>(
                    w, scales, x, y, rows, cols, 1, nullptr, 0, ids, topk, per_expert_input);
            else
                u4h_matvec_k<1, __nv_bfloat16, 2, 12, 0, true, 1, false, 8><<<grid2, 256, 0, stream>>>(
                    w, scales, x, y, rows, cols, 1, nullptr, 0, ids, topk, per_expert_input);
            return;
        }
        if (cols > 768 && (nc_mt == 2 || nc_mt == 4)) {
            const dim3 grid2(unsigned(rows / 32), unsigned(n * topk));
            if (fmt == 5)
                u4h_matvec_k<1, __nv_bfloat16, 2, 5, 0, true, 1, false, 8><<<grid2, 256, 0, stream>>>(
                    w, scales, x, y, rows, cols, 1, nullptr, 0, ids, topk, per_expert_input);
            else
                u4h_matvec_k<1, __nv_bfloat16, 2, 12, 0, true, 1, false, 8><<<grid2, 256, 0, stream>>>(
                    w, scales, x, y, rows, cols, 1, nullptr, 0, ids, topk, per_expert_input);
            return;
        }
    }
    const dim3 grid(unsigned((rows + 15) / 16), unsigned(n * topk));
    if (fmt == 18 || fmt == 19 || fmt == 20) {
        const auto it = g_exp_mv_mode.find({fmt, rows, cols});
        const int mode = (it != g_exp_mv_mode.end()) ? it->second : 1;
        if (fmt == 18) launch_expert_mv_mode<18>(mode, w, scales, x, y, rows, cols, ids, n, topk, per_expert_input, stream);
        else if (fmt == 19) launch_expert_mv_mode<19>(mode, w, scales, x, y, rows, cols, ids, n, topk, per_expert_input, stream);
        else launch_expert_mv_mode<20>(mode, w, scales, x, y, rows, cols, ids, n, topk, per_expert_input, stream);
        return;
    }
#define TQ_KEXP_NW(F, NW) u4h_matvec_k<1, __nv_bfloat16, 1, F, 0, true, 1, false, NW><<<grid, (NW) * 32, 0, stream>>>( \
        w, scales, x, y, rows, cols, 1, nullptr, 0, ids, topk, per_expert_input)
#define TQ_KEXP(F) (cols <= 256 ? TQ_KEXP_NW(F, 2) : cols <= 512 ? TQ_KEXP_NW(F, 4) : TQ_KEXP_NW(F, 8))
#define TQ_KEXP_MT2(F) do { \
    if (expert_mt(F) == 2 && cols > 512 && (rows % 32) == 0) { \
        const dim3 grid2(unsigned(rows / 32), unsigned(n * topk)); \
        u4h_matvec_k<1, __nv_bfloat16, 2, F, 0, true, 1, false, 8><<<grid2, 256, 0, stream>>>( \
            w, scales, x, y, rows, cols, 1, nullptr, 0, ids, topk, per_expert_input); \
    } else { TQ_KEXP(F); } \
} while (0)
    switch (fmt) {
    case 0: TQ_KEXP(0); break;
    case 1: TQ_KEXP(1); break;
    case 2: TQ_KEXP(2); break;
    case 4: TQ_KEXP(4); break;
    case 5: TQ_KEXP(5); break;
    case 6: TQ_KEXP(6); break;
    case 7: TQ_KEXP(7); break;
    case 8: TQ_KEXP_MT2(8); break;
    case 9: TQ_KEXP(9); break;
    case 10: TQ_KEXP(10); break;
    case 11: TQ_KEXP_MT2(11); break;
    case 12: TQ_KEXP(12); break;
    case 13: TQ_KEXP(13); break;
    case 14: TQ_KEXP(14); break;
    case 15: TQ_KEXP(15); break;
    case 16: TQ_KEXP(16); break;
    case 17: TQ_KEXP(17); break;
    default: throw std::invalid_argument("k_expert_matvec: unsupported format");
    }
#undef TQ_KEXP_MT2
#undef TQ_KEXP
#undef TQ_KEXP_NW
}

void calibrate_expert_matvec(int fmt, const uint8_t * w, const void * aux, int rows, int cols, int slots, int topk, cudaStream_t stream) {
    if (!tqllm::has_mma_m16n8() || (fmt != 18 && fmt != 19 && fmt != 20) || cols <= 512 || slots < topk || topk <= 0) return;
    const ExpMvKey key{fmt, rows, cols};
    if (g_exp_mv_mode.count(key)) return;
    constexpr int R = 8;
    __half * x = nullptr;
    __nv_bfloat16 * y = nullptr;
    int * d_ids = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    bool ok = cudaMalloc(&x, size_t(cols) * 2) == cudaSuccess &&
              cudaMalloc(&y, size_t(topk) * rows * 2) == cudaSuccess &&
              cudaMalloc(&d_ids, size_t(R) * topk * sizeof(int)) == cudaSuccess &&
              cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
    int best_mode = 1;
    if (ok) {
        std::vector<int> h_ids(size_t(R) * topk);
        for (int r = 0; r < R; ++r) {
            for (int k = 0; k < topk; ++k) h_ids[size_t(r) * topk + k] = int((int64_t(r) * topk + k) * 19 % slots);
        }
        cudaMemsetAsync(x, 0, size_t(cols) * 2, stream);
        cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice, stream);
        const auto * sc = static_cast<const __half2 *>(aux);
        float best_ms = 1e30f;
        for (int mode : {1, 5, 2, 4}) {
            auto run = [&](int i) {
                const int * ids_i = d_ids + size_t(i % R) * topk;
                if (fmt == 18) launch_expert_mv_mode<18>(mode, w, sc, x, y, rows, cols, ids_i, 1, topk, false, stream);
                else if (fmt == 19) launch_expert_mv_mode<19>(mode, w, sc, x, y, rows, cols, ids_i, 1, topk, false, stream);
                else launch_expert_mv_mode<20>(mode, w, sc, x, y, rows, cols, ids_i, 1, topk, false, stream);
            };
            for (int i = 0; i < 4; ++i) run(i);
            cudaEventRecord(e0, stream);
            for (int i = 0; i < 16; ++i) run(i);
            cudaEventRecord(e1, stream);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            if (ms < best_ms * 0.99f) {
                best_ms = ms;
                best_mode = mode;
            }
        }
        if (cudaGetLastError() != cudaSuccess) best_mode = 1;
    } else {
        cudaGetLastError();
    }
    if (x) cudaFree(x);
    if (y) cudaFree(y);
    if (d_ids) cudaFree(d_ids);
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    g_exp_mv_mode[key] = best_mode;
}


// row tiles per CTA of the dedup launches, per u4h format: [0] the paired gate / up launch (default 1), [1] the single
// launch (default 2). Per row the k split, MMA order and 8-warp reduction do not depend on MT: the same bits.
static int g_dedup_mt[32][2] = {};
static int dedup_mt(int fmt, bool paired) {
    if (fmt >= 0 && fmt < 32) {
        if (const int v = g_dedup_mt[fmt][paired ? 0 : 1]; v > 0) return v;
    }
    return paired ? 1 : 2;
}
void set_dedup_mt(int fmt, int paired_mt, int single_mt) {
    if (fmt < 0 || fmt >= 32) return;
    if ((paired_mt && paired_mt != 1 && paired_mt != 2) || (single_mt && single_mt != 1 && single_mt != 2 && single_mt != 4))
        throw std::invalid_argument("set_dedup_mt: paired 1 / 2, single 1 / 2 / 4 (0: default)");
    g_dedup_mt[fmt][0] = paired_mt, g_dedup_mt[fmt][1] = single_mt;
}

// the decode dedup kernel of quant_u4h_dedup.inc (IQ3_XXS, IQ2_S; the same bits as u4h_matvec_k) for tiled expert banks
// (the layout it was measured on: untiled IQ3_XXS ran 4-10 % slower): on unless calibrate_dedup_pf timed it slower on this GPU
// or set_dedup_fast turned it off
static bool g_dedup_fast_off[32] = {};
void set_dedup_fast(int fmt, bool on) { if (fmt >= 0 && fmt < 32) g_dedup_fast_off[fmt] = !on; }
bool dedup_fast_enabled(int fmt) { return fmt >= 0 && fmt < 32 && dedup_fast_fmt(fmt) && !g_dedup_fast_off[fmt]; }
static bool dedup_fast_launch(int fmt, const uint8_t * wa, const void * auxa, const uint8_t * wb, const void * auxb, const __half * x,
                              __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, int cols, const int * dmap, int groups, cudaStream_t stream) {
    if (!current_dev_tiled_experts() || !dedup_fast_enabled(fmt) || rows % (16 * dedup_fast_mt(fmt)) || cols % 256) return false;
    const dim3 grid(unsigned(rows / (16 * dedup_fast_mt(fmt))), unsigned(std::min(groups, kDedupGridGroups)), wb ? 2u : 1u);
    const auto * sa = static_cast<const __half2 *>(auxa), * sb = static_cast<const __half2 *>(auxb);
    if (fmt == 5) u4h_dedup_k<5, dedup_fast_mt(5)><<<grid, 256, 0, stream>>>(wa, sa, x, ya, rows, cols, dmap, groups, wb, sb, yb);
    else u4h_dedup_k<10, dedup_fast_mt(10)><<<grid, 256, 0, stream>>>(wa, sa, x, ya, rows, cols, dmap, groups, wb, sb, yb);
    return true;
}

void k_expert_matvec_dedup(int fmt, const uint8_t * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                           int rows, int cols, const int * dmap, int groups, cudaStream_t stream) {
    if (!tqllm::has_mma_m16n8() && volta::ex_supported(fmt))
        return volta::ex_matvec(fmt, w, aux, nullptr, nullptr, x, y, nullptr, rows, cols, dmap, groups, 1, false, true, stream);
    tqllm::require_mma("k_expert_matvec_dedup");
    if (!w || !aux || !x || !y || !dmap || rows <= 0 || cols <= 0 || cols % (fmt == 14 || fmt == 16 ? 128 : fmt == 15 || fmt == 18 || fmt == 19 || fmt == 20 || fmt == 0 ? 64 : 256) || groups <= 0 || groups > 65535)
        throw std::invalid_argument("k_expert_matvec_dedup: invalid shape");
    // Two 16-row tiles per block (MT 2: per row the same k split and MMA order, bit-identical; GB10 down IQ4_NL 100
    // groups 371 -> 330 us, the paired gate / up launch below stays at MT 1: IQ3_XXS 572 -> 611 us with MT 2)
    // groups beyond the grid are walked by its blocks (a device-built map is padded with slot -1 after its groups)
    // row tiles per block: dedup_mt (per format, default 2)
    if (expert_mt(fmt) == 2 &&
        k_iq_vec_matvec_dedup(fmt, w, aux, x, y, rows, cols, dmap, groups, current_dev_tiled_experts(), stream))
        return;
    if (dedup_fast_launch(fmt, w, aux, nullptr, nullptr, x, y, nullptr, rows, cols, dmap, groups, stream)) return;
    const int mt = dedup_mt(fmt, false);
    const dim3 grid(unsigned((rows + 16 * mt - 1) / (16 * mt)), unsigned(std::min(groups, kDedupGridGroups)));
    const auto * sc = static_cast<const __half2 *>(aux);
#define TQ_DEDUP_MT_NW(F, M, NW) u4h_matvec_k<tqllm_cuda::kDedupCols, __nv_bfloat16, M, F, 0, true, 1, false, NW><<<grid, (NW) * 32, 0, stream>>>(w, sc, x, y, rows, cols, 0, nullptr, 0, dmap, 1, false, nullptr, nullptr, nullptr, groups)
#define TQ_DEDUP_MT(F, M) (cols <= 512 ? TQ_DEDUP_MT_NW(F, M, 4) : TQ_DEDUP_MT_NW(F, M, 8))
#define TQ_DEDUP(F) (mt == 4 ? TQ_DEDUP_MT(F, 4) : mt == 1 ? TQ_DEDUP_MT(F, 1) : TQ_DEDUP_MT(F, 2))
    switch (fmt) {
        case 0: TQ_DEDUP(0); break;
        case 1: TQ_DEDUP(1); break;
        case 2: TQ_DEDUP(2); break;
        case 4: TQ_DEDUP(4); break;
        case 5: TQ_DEDUP(5); break;
        case 6: TQ_DEDUP(6); break;
        case 7: TQ_DEDUP(7); break;
        case 8: TQ_DEDUP(8); break;
        case 9: TQ_DEDUP(9); break;
        case 10: TQ_DEDUP(10); break;
        case 11: k_iq1s_expert_matvec_dedup(w, aux, x, y, rows, cols, dmap, groups, mt, stream); break;
        case 12: TQ_DEDUP(12); break;
        case 13: TQ_DEDUP(13); break;
        case 14: TQ_DEDUP(14); break;
        case 15: TQ_DEDUP(15); break;
        case 16: TQ_DEDUP(16); break;
        case 17: k_iq1m_expert_matvec_dedup(w, aux, x, y, rows, cols, dmap, groups, mt, stream); break;
        case 18: TQ_DEDUP(18); break;
        case 19: TQ_DEDUP(19); break;
        case 20: TQ_DEDUP(20); break;
        default: throw std::invalid_argument("k_expert_matvec_dedup: unsupported format");
    }
#undef TQ_DEDUP
#undef TQ_DEDUP_MT
#undef TQ_DEDUP_MT_NW
}

void set_tiled_experts(bool on) {
    std::lock_guard<std::mutex> lk(g_dispatch_mu);
    const int v = on ? 1 : 0;
    const int dev = current_cuda_dev();
    g_dev_tiled_experts[size_t(dev)].store(on, std::memory_order_release);
    if (g_dev_tiled_refs[dev][0] == 0 && g_dev_tiled_refs[dev][1] == 0) g_dev_tiled_base[dev] = on;
    cudaMemcpyToSymbol(c_tiled_experts, &v, sizeof v);
    quant_i8_set_tiled(v);
    quant_iq1s_dedup_set_tiled(v);
}
bool is_tiled_experts() {
    return current_dev_tiled_experts();
}
void acquire_tiled_experts(bool on) {
    std::lock_guard<std::mutex> lk(g_dispatch_mu);
    const int want = on ? 1 : 0, other = want ^ 1;
    const int dev = current_cuda_dev();
    if (g_dev_tiled_refs[dev][other] > 0)
        throw std::logic_error("set_tiled_experts: conflicting tiled/untiled engines cannot share a GPU");
    if (g_dev_tiled_refs[dev][0] == 0 && g_dev_tiled_refs[dev][1] == 0)
        g_dev_tiled_base[dev] = g_dev_tiled_experts[size_t(dev)].load(std::memory_order_relaxed);
    ++g_dev_tiled_refs[dev][want];
    g_dev_tiled_experts[size_t(dev)].store(on, std::memory_order_release);
    // Always sync the current device's __constant__ symbol (cudaMemcpyToSymbol is per-device).
    cudaMemcpyToSymbol(c_tiled_experts, &want, sizeof want);
    quant_i8_set_tiled(want);
    quant_iq1s_dedup_set_tiled(want);
}
void release_tiled_experts(bool on) noexcept {
    std::lock_guard<std::mutex> lk(g_dispatch_mu);
    const int want = on ? 1 : 0;
    const int dev = current_cuda_dev();
    const bool dev_zero = g_dev_tiled_refs[dev][want] > 0 && --g_dev_tiled_refs[dev][want] == 0;
    if (dev_zero && g_dev_tiled_refs[dev][want ^ 1] == 0) {
        const bool prev_b = g_dev_tiled_base[dev];
        const int prev = prev_b ? 1 : 0;
        g_dev_tiled_experts[size_t(dev)].store(prev_b, std::memory_order_release);
        (void) cudaMemcpyToSymbol(c_tiled_experts, &prev, sizeof prev);
        quant_i8_set_tiled(prev);
        quant_iq1s_dedup_set_tiled(prev);
    }
}
int tiled_block_bytes(int fmt) { return tiled_bpb(fmt); }
void tile_expert_rows(const char * src, char * dst, int rows, int k, int bpb) {
    const int nb = k / 32;
    for (int r = 0; r < rows; ++r)
        for (int s = 0; s < nb; ++s) {
            const int64_t to = (((int64_t(r >> 4) * (nb >> 2) + (s >> 2)) * 16 + (r & 15)) * 4 + (s & 3)) * bpb;
            std::memcpy(dst + to, src + (int64_t(r) * nb + s) * bpb, size_t(bpb));
        }
}
void tile_expert_rows_device(char * p, int count, int rows, int k, int bpb, cudaStream_t s) {
    if (!p || count <= 0 || rows % 16 || (k / 32) % 4 || bpb <= 0) throw std::invalid_argument("tile_expert_rows_device: invalid shape");
    const int nb = k / 32;
    const size_t stride = size_t(rows) * nb * size_t(bpb);
    void * tmp = nullptr;
    if (cudaMallocAsync(&tmp, stride * size_t(count), s) != cudaSuccess) throw std::runtime_error("tile_expert_rows_device: out of memory");
    cudaMemcpyAsync(tmp, p, stride * size_t(count), cudaMemcpyDeviceToDevice, s);
    const int64_t n = int64_t(rows) * nb * count;
    tile_rows_k<<<unsigned((n + 255) / 256), 256, 0, s>>>(static_cast<const char *>(tmp), p, rows, nb, bpb, count, stride);
    cudaFreeAsync(tmp, s);
}
// gate and up in one launch (grid z = 2): same blocks, same per-row math as two k_expert_matvec_dedup calls
void k_expert_matvec2(int fmt, const uint8_t * wa, const void * auxa, const uint8_t * wb, const void * auxb, const __half * x,
                      __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, int cols, const int * ids, int n, int topk, cudaStream_t stream) {
    if (!tqllm::has_mma_m16n8() && volta::ex_supported(fmt))
        return volta::ex_matvec(fmt, wa, auxa, wb, auxb, x, ya, yb, rows, cols, ids, n * topk, topk, false, false, stream);
    tqllm::require_mma("k_expert_matvec2");
    if (!wa || !auxa || !wb || !auxb || !x || !ya || !yb || !ids || rows <= 0 || cols <= 0 ||
        cols % (fmt == 14 || fmt == 16 ? 128 : fmt == 15 || fmt == 18 || fmt == 19 || fmt == 20 || fmt == 0 ? 64 : 256) || n <= 0 || topk <= 0 || int64_t(n) * topk > 65535)
        throw std::invalid_argument("k_expert_matvec2: invalid shape");
    if (n <= 8 && expert_mt(fmt) == 2 &&
        k_iq_vec_matvec2(fmt, wa, auxa, wb, auxb, x, ya, yb, rows, cols, ids, n, topk, current_dev_tiled_experts(), stream))
        return;
    // Match k_expert_matvec warp count (NW=2/4) for cols <= 512 without extra kernel instantiations.
    if (cols <= 512) {
        k_expert_matvec(fmt, wa, auxa, x, ya, rows, cols, ids, n, topk, false, stream);
        k_expert_matvec(fmt, wb, auxb, x, yb, rows, cols, ids, n, topk, false, stream);
        return;
    }
    const dim3 grid(unsigned((rows + 15) / 16), unsigned(n * topk), 2u);
    const auto * sa = static_cast<const __half2 *>(auxa); const auto * sb = static_cast<const __half2 *>(auxb);
#define TQ_PAIR(F) u4h_matvec_k<1, __nv_bfloat16, 1, F, 0, true><<<grid, 256, 0, stream>>>(wa, sa, x, ya, rows, cols, 1, nullptr, 0, ids, topk, false, wb, sb, yb)
#define TQ_PAIR_MT2(F) do { \
    if (expert_mt(F) == 2 && (rows % 32) == 0) { \
        const dim3 grid2(unsigned(rows / 32), unsigned(n * topk), 2u); \
        u4h_matvec_k<1, __nv_bfloat16, 2, F, 0, true><<<grid2, 256, 0, stream>>>(wa, sa, x, ya, rows, cols, 1, nullptr, 0, ids, topk, false, wb, sb, yb); \
    } else { TQ_PAIR(F); } \
} while (0)
    switch (fmt) {
        case 0: TQ_PAIR(0); break;
        case 1: TQ_PAIR(1); break;
        case 2: TQ_PAIR(2); break;
        case 4: TQ_PAIR(4); break;
        case 5: TQ_PAIR(5); break;
        case 6: TQ_PAIR(6); break;
        case 7: TQ_PAIR(7); break;
        case 8: TQ_PAIR_MT2(8); break;
        case 9: TQ_PAIR(9); break;
        case 10: TQ_PAIR(10); break;
        case 11: TQ_PAIR_MT2(11); break;
        case 12: TQ_PAIR(12); break;
        case 13: TQ_PAIR(13); break;
        case 14: TQ_PAIR(14); break;
        case 15: TQ_PAIR(15); break;
        case 16: TQ_PAIR(16); break;
        case 17: TQ_PAIR(17); break;
        case 18: TQ_PAIR(18); break;
        case 19: TQ_PAIR(19); break;
        case 20: TQ_PAIR(20); break;
        default: throw std::invalid_argument("k_expert_matvec2: unsupported format");
    }
#undef TQ_PAIR_MT2
#undef TQ_PAIR
}

// paired dedup launch with the prefetching variant on or off (both bit-identical, test-expert-dedup)
static void dedup2_launch(int fmt, const uint8_t * wa, const void * auxa, const uint8_t * wb, const void * auxb, const __half * x,
                          __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, int cols, const int * dmap, int groups, bool pf, cudaStream_t stream) {
    if (expert_mt(fmt) == 2 &&
        k_iq_vec_matvec_dedup2(fmt, wa, auxa, wb, auxb, x, ya, yb, rows, cols, dmap, groups, current_dev_tiled_experts(), stream))
        return;
    if (!pf && dedup_fast_launch(fmt, wa, auxa, wb, auxb, x, ya, yb, rows, cols, dmap, groups, stream)) return;
    const int mt = pf ? 1 : dedup_mt(fmt, true);  // the prefetching variant is MT 1 only
    const dim3 grid(unsigned((rows + 16 * mt - 1) / (16 * mt)), unsigned(std::min(groups, kDedupGridGroups)), 2u);
    const auto * sa = static_cast<const __half2 *>(auxa); const auto * sb = static_cast<const __half2 *>(auxb);
#define TQ_DEDUP2(F) (mt == 2 ? u4h_matvec_k<tqllm_cuda::kDedupCols, __nv_bfloat16, 2, F, 0, true><<<grid, 256, 0, stream>>>(wa, sa, x, ya, rows, cols, 0, nullptr, 0, dmap, 1, false, wb, sb, yb, groups) : pf ? u4h_matvec_k<tqllm_cuda::kDedupCols, __nv_bfloat16, 1, F, 1, true><<<grid, 256, 0, stream>>>(wa, sa, x, ya, rows, cols, 0, nullptr, 0, dmap, 1, false, wb, sb, yb, groups) \
                         : u4h_matvec_k<tqllm_cuda::kDedupCols, __nv_bfloat16, 1, F, 0, true><<<grid, 256, 0, stream>>>(wa, sa, x, ya, rows, cols, 0, nullptr, 0, dmap, 1, false, wb, sb, yb, groups))
    switch (fmt) {
        case 0: TQ_DEDUP2(0); break;
        case 1: TQ_DEDUP2(1); break;
        case 2: TQ_DEDUP2(2); break;
        case 4: TQ_DEDUP2(4); break;
        case 5: TQ_DEDUP2(5); break;
        case 6: TQ_DEDUP2(6); break;
        case 7: TQ_DEDUP2(7); break;
        case 8: TQ_DEDUP2(8); break;
        case 9: TQ_DEDUP2(9); break;
        case 10: TQ_DEDUP2(10); break;
        case 11: k_iq1s_expert_matvec_dedup2(wa, auxa, wb, auxb, x, ya, yb, rows, cols, dmap, groups, mt, pf, stream); break;
        case 12: TQ_DEDUP2(12); break;
        case 13: TQ_DEDUP2(13); break;
        case 14: TQ_DEDUP2(14); break;
        case 15: TQ_DEDUP2(15); break;
        case 16: TQ_DEDUP2(16); break;
        case 17: k_iq1m_expert_matvec_dedup2(wa, auxa, wb, auxb, x, ya, yb, rows, cols, dmap, groups, mt, pf, stream); break;
        case 18: TQ_DEDUP2(18); break;
        case 19: TQ_DEDUP2(19); break;
        case 20: TQ_DEDUP2(20); break;
        default: throw std::invalid_argument("k_expert_matvec_dedup2: unsupported format");
    }
#undef TQ_DEDUP2
}

// group count from which the paired launch takes the prefetching variant, per u4h format: measured at start-up on the
// real banks (calibrate_dedup_pf); 160 until then (GB10 IQ formats, untiled: 99 groups -2..-6 %, 30 groups +6..+9 %)
static int g_dedup_pf_min[32] = {};
static int dedup_pf_min(int fmt) { const int v = fmt >= 0 && fmt < 32 ? g_dedup_pf_min[fmt] : 0; return v > 0 ? v : 160; }
void set_dedup_pf_min(int fmt, int groups) { if (fmt >= 0 && fmt < 32) g_dedup_pf_min[fmt] = groups; }
int dedup_pf_threshold(int fmt) { return dedup_pf_min(fmt); }

static std::atomic<int> g_u4h_gemm_trim{-1};
void set_u4h_gemm_trim(bool on) { g_u4h_gemm_trim.store(on ? 1 : 0, std::memory_order_relaxed); }
bool u4h_gemm_trim_enabled() {
    int v = g_u4h_gemm_trim.load(std::memory_order_relaxed);
    if (v < 0) {
        v = tqllm::debug_on("u4h_gemm_trim") ? 1 : 0;
        g_u4h_gemm_trim.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

void k_expert_matvec_dedup2(int fmt, const uint8_t * wa, const void * auxa, const uint8_t * wb, const void * auxb, const __half * x,
                            __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, int cols, const int * dmap, int groups, cudaStream_t stream) {
    if (!tqllm::has_mma_m16n8() && volta::ex_supported(fmt))
        return volta::ex_matvec(fmt, wa, auxa, wb, auxb, x, ya, yb, rows, cols, dmap, groups, 1, false, true, stream);
    tqllm::require_mma("k_expert_matvec_dedup2");
    if (!wa || !auxa || !wb || !auxb || !x || !ya || !yb || !dmap || rows <= 0 || cols <= 0 || cols % (fmt == 14 || fmt == 16 ? 128 : fmt == 15 || fmt == 18 || fmt == 19 || fmt == 20 || fmt == 0 ? 64 : 256) || groups <= 0 || groups > 65535)
        throw std::invalid_argument("k_expert_matvec_dedup2: invalid shape");
    dedup2_launch(fmt, wa, auxa, wb, auxb, x, ya, yb, rows, cols, dmap, groups, groups >= dedup_pf_min(fmt), stream);
}

bool k_has_expert_matvec2_swiglu(int fmt) {
    return !tqllm::has_mma_m16n8() && volta::ex_swiglu_supported(fmt, fmt);
}

void k_expert_matvec2_swiglu(int fmt, const uint8_t * wg, const void * auxg, const uint8_t * wu, const void * auxu, const __half * x,
                             __half * ax, int rows, int cols, const int * ids, int n, int topk, cudaStream_t stream) {
    if (!k_has_expert_matvec2_swiglu(fmt)) throw std::invalid_argument("k_expert_matvec2_swiglu: unsupported format or arch");
    volta::ex_matvec_swiglu(fmt, fmt, wg, auxg, wu, auxu, x, ax, rows, cols, ids, n * topk, topk, false, stream);
}

void k_expert_matvec_dedup2_swiglu(int fmt, const uint8_t * wg, const void * auxg, const uint8_t * wu, const void * auxu, const __half * x,
                                   __half * ax, int rows, int cols, const int * dmap, int groups, cudaStream_t stream) {
    if (!tqllm::has_mma_m16n8() && volta::ex_swiglu_supported(fmt, fmt))
        return volta::ex_matvec_swiglu(fmt, fmt, wg, auxg, wu, auxu, x, ax, rows, cols, dmap, groups, 1, true, stream);
    tqllm::require_mma("k_expert_matvec_dedup2_swiglu");
    if ((fmt != 13 && fmt != 16) || !wg || !auxg || !wu || !auxu || !x || !ax || !dmap || rows <= 0 || cols <= 0 ||
        cols % (fmt == 16 ? 128 : 256) || groups <= 0 || groups > 65535)
        throw std::invalid_argument("k_expert_matvec_dedup2_swiglu: invalid shape");
    const dim3 grid(unsigned((rows + 15) / 16), unsigned(std::min(groups, kDedupGridGroups)));
    if (fmt == 16) {
        static const bool nw4 = (tqllm::device_caps().cc >= 121);
        if (nw4)
            u4h_dedup2_swiglu_k<16, 4><<<grid, 128, 0, stream>>>(wg, static_cast<const __half2 *>(auxg), wu, static_cast<const __half2 *>(auxu),
                                                                 x, ax, rows, cols, dmap, groups);
        else
            u4h_dedup2_swiglu_k<16, 8><<<grid, 256, 0, stream>>>(wg, static_cast<const __half2 *>(auxg), wu, static_cast<const __half2 *>(auxu),
                                                                 x, ax, rows, cols, dmap, groups);
    } else
        u4h_dedup2_swiglu_k<13><<<grid, 256, 0, stream>>>(wg, static_cast<const __half2 *>(auxg), wu, static_cast<const __half2 *>(auxu),
                                                          x, ax, rows, cols, dmap, groups);
}

int calibrate_dedup_pf(int fmt, const uint8_t * wa, const void * auxa, const uint8_t * wb, const void * auxb, int rows, int cols,
                       int slots, cudaStream_t stream) {
    if (!tqllm::has_mma_m16n8()) return dedup_pf_min(fmt);  // Volta: one expert kernel (volta_expert.cu), nothing to calibrate
    if (fmt < 0 || fmt >= 32 || !wa || !wb || rows <= 0 || cols <= 0 || slots < 16) return dedup_pf_min(fmt);
    constexpr int C = 2, ntok = 8;  // 2 columns per expert (a 4-8 stream verify block), 8 input rows
    std::vector<int> counts;
    for (int g : {16, 32, 48, 64, 96, 128, 160, 192, 256, 320, 384}) if (g <= slots) counts.push_back(g);
    const int gmax = counts.back(), R = 4;  // R disjoint-ish expert sets per count, rotated so the weights come from DRAM
    __half * x = nullptr; __nv_bfloat16 * ya = nullptr, * yb = nullptr; int * dm = nullptr; cudaEvent_t e0 = nullptr, e1 = nullptr;
    const size_t yrows = size_t(gmax) * C;
    bool ok = cudaMalloc(&x, size_t(ntok) * cols * 2) == cudaSuccess && cudaMalloc(&ya, yrows * rows * 2) == cudaSuccess &&
              cudaMalloc(&yb, yrows * rows * 2) == cudaSuccess && cudaMalloc(&dm, size_t(R) * gmax * kDedupStride * 4) == cudaSuccess &&
              cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
    int found = 0;
    if (ok) {
        cudaMemsetAsync(x, 0, size_t(ntok) * cols * 2, stream);
        // first the decode dedup kernel against u4h_matvec_k at a decode count (32 groups), 7 interleaved rounds, median: it
        // stays on only if at least 2 % faster here; the prefetch threshold below is then timed against the kernel kept
        if (dedup_fast_enabled(fmt) && slots >= 32) {
            std::vector<int> map(size_t(R) * 32 * kDedupStride, -1);
            for (int r = 0; r < R; ++r)
                for (int g = 0; g < 32; ++g) {
                    int * e = map.data() + (size_t(r) * 32 + g) * kDedupStride;
                    e[0] = int((int64_t(r) * 32 + g) * 37 % slots); e[1] = C;
                    for (int c = 0; c < C; ++c) { e[2 + c] = (g + c) % ntok; e[2 + kDedupCols + c] = g * C + c; }
                }
            cudaMemcpyAsync(dm, map.data(), map.size() * 4, cudaMemcpyHostToDevice, stream);
            std::vector<float> t[2];
            for (int round = 0; round < 7; ++round)
                for (int v = 0; v < 2; ++v) {
                    set_dedup_fast(fmt, v == 1);
                    auto run = [&](int i) { dedup2_launch(fmt, wa, auxa, wb, auxb, x, ya, yb, rows, cols, dm + size_t(i % R) * 32 * kDedupStride, 32, false, stream); };
                    for (int i = 0; i < 4; ++i) run(i);
                    cudaEventRecord(e0, stream);
                    for (int i = 0; i < 12; ++i) run(i);
                    cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
                    float ms = 0; cudaEventElapsedTime(&ms, e0, e1); t[v].push_back(ms);
                }
            for (auto & v : t) std::sort(v.begin(), v.end());
            set_dedup_fast(fmt, t[1][3] < 0.98f * t[0][3]);
        }
        std::vector<float> t_pf(counts.size()), t_np(counts.size());
        for (size_t ci = 0; ci < counts.size(); ++ci) {
            const int G = counts[ci];
            std::vector<int> map(size_t(R) * G * kDedupStride, -1);
            for (int r = 0; r < R; ++r)
                for (int g = 0; g < G; ++g) {
                    int * e = map.data() + (size_t(r) * G + g) * kDedupStride;
                    e[0] = int((int64_t(r) * G + g) * 37 % slots); e[1] = C;
                    for (int c = 0; c < C; ++c) { e[2 + c] = (g + c) % ntok; e[2 + kDedupCols + c] = g * C + c; }
                }
            cudaMemcpyAsync(dm, map.data(), map.size() * 4, cudaMemcpyHostToDevice, stream);
            for (int v = 0; v < 2; ++v) {
                const bool pf = v == 1;
                auto run = [&](int i) { dedup2_launch(fmt, wa, auxa, wb, auxb, x, ya, yb, rows, cols, dm + size_t(i % R) * G * kDedupStride, G, pf, stream); };
                for (int i = 0; i < 4; ++i) run(i);
                cudaEventRecord(e0, stream);
                for (int i = 0; i < 12; ++i) run(i);
                cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
                float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
                (pf ? t_pf : t_np)[ci] = ms;
            }
        }
        // the smallest count from which the prefetching variant is faster at every larger measured count
        found = INT32_MAX;
        for (size_t ci = counts.size(); ci-- > 0;) {
            if (t_pf[ci] < 0.98f * t_np[ci]) found = counts[ci]; else break;
        }
        ok = cudaGetLastError() == cudaSuccess;
    }
    cudaFree(x); cudaFree(ya); cudaFree(yb); cudaFree(dm);
    if (e0) cudaEventDestroy(e0); if (e1) cudaEventDestroy(e1);
    if (!ok) { cudaGetLastError(); return dedup_pf_min(fmt); }
    set_dedup_pf_min(fmt, found);
    return found;
}

void k_expert_gemm(int fmt, const uint8_t * w, const void * aux, const __half * x,
                   __nv_bfloat16 * y, int rows, int cols, const int * counts, const int * groups,
                   int capacity, int experts, int topk, bool per_expert_input, cudaStream_t stream) {
    if (!tqllm::has_mma_m16n8() && volta::ex_supported(fmt))
        return volta::ex_gemm(fmt, w, aux, x, y, rows, cols, counts, groups, capacity, experts, topk, per_expert_input, stream);
    tqllm::require_mma("k_expert_gemm");
    const int k_align = (fmt == 14 || fmt == 16) ? 128
                      : (fmt == 0 || fmt == 15 || fmt == 18 || fmt == 19 || fmt == 20) ? 64
                      : 256;
    if (!w || !aux || !x || !y || !counts || !groups || rows <= 0 || cols <= 0 ||
        cols % k_align || capacity <= 0 || capacity > 65535 * 64 ||
        experts <= 0 || experts > 65535 || topk <= 0)
        throw std::invalid_argument("k_expert_gemm: invalid shape");
    const dim3 grid(unsigned((rows + 63) / 64), unsigned((capacity + 63) / 64), unsigned(experts));
    const auto * scales = static_cast<const __half2 *>(aux);
    const bool trim = u4h_gemm_trim_enabled();
    // Same family coverage as k_expert_matvec: u4h_gemm_k<FMT, GROUPED> is generic in FMT
    // (its GROUPED branch only reads counts/groups and offsets source_row), so prefill
    // stays bit-identical to a row-sliced dense gemm().
    switch (fmt) {
    case 0: u4h_gemm_k<0, true><<<grid, 256, 0, stream>>>(w, scales, x, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input, nullptr, nullptr, nullptr, trim); break;
    case 1: u4h_gemm_k<1, true><<<grid, 256, 0, stream>>>(w, scales, x, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input, nullptr, nullptr, nullptr, trim); break;
    case 2: u4h_gemm_k<2, true><<<grid, 256, 0, stream>>>(w, scales, x, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input, nullptr, nullptr, nullptr, trim); break;
    case 4: u4h_gemm_k<4, true><<<grid, 256, 0, stream>>>(w, scales, x, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input, nullptr, nullptr, nullptr, trim); break;
    case 5: u4h_gemm_k<5, true><<<grid, 256, 0, stream>>>(w, scales, x, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input, nullptr, nullptr, nullptr, trim); break;
    case 6: u4h_gemm_k<6, true><<<grid, 256, 0, stream>>>(w, scales, x, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input, nullptr, nullptr, nullptr, trim); break;
    case 7: u4h_gemm_k<7, true><<<grid, 256, 0, stream>>>(w, scales, x, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input, nullptr, nullptr, nullptr, trim); break;
    case 8: u4h_gemm_k<8, true><<<grid, 256, 0, stream>>>(w, scales, x, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input, nullptr, nullptr, nullptr, trim); break;
    case 9: u4h_gemm_k<9, true><<<grid, 256, 0, stream>>>(w, scales, x, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input, nullptr, nullptr, nullptr, trim); break;
    case 10: u4h_gemm_k<10, true><<<grid, 256, 0, stream>>>(w, scales, x, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input, nullptr, nullptr, nullptr, trim); break;
    case 11: u4h_gemm_k<11, true><<<grid, 256, 0, stream>>>(w, scales, x, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input, nullptr, nullptr, nullptr, trim); break;
    case 12: u4h_gemm_k<12, true><<<grid, 256, 0, stream>>>(w, scales, x, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input, nullptr, nullptr, nullptr, trim); break;
    case 13: u4h_gemm_k<13, true><<<grid, 256, 0, stream>>>(w, scales, x, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input, nullptr, nullptr, nullptr, trim); break;
    case 14: u4h_gemm_k<14, true><<<grid, 256, 0, stream>>>(w, scales, x, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input, nullptr, nullptr, nullptr, trim); break;
    case 15: u4h_gemm_k<15, true><<<grid, 256, 0, stream>>>(w, scales, x, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input, nullptr, nullptr, nullptr, trim); break;
    case 16: u4h_gemm_k<16, true><<<grid, 256, 0, stream>>>(w, scales, x, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input, nullptr, nullptr, nullptr, trim); break;
    case 17: u4h_gemm_k<17, true><<<grid, 256, 0, stream>>>(w, scales, x, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input, nullptr, nullptr, nullptr, trim); break;
    case 18: u4h_gemm_k<18, true><<<grid, 256, 0, stream>>>(w, scales, x, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input, nullptr, nullptr, nullptr, trim); break;
    case 19: u4h_gemm_k<19, true><<<grid, 256, 0, stream>>>(w, scales, x, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input, nullptr, nullptr, nullptr, trim); break;
    case 20: u4h_gemm_k<20, true><<<grid, 256, 0, stream>>>(w, scales, x, y, rows, cols, capacity, rows, counts, groups, capacity, topk, per_expert_input, nullptr, nullptr, nullptr, trim); break;
    default: throw std::invalid_argument("k_expert_gemm: unsupported format");
    }
}

// gate + up in one grouped launch with the swiglu epilogue (library only): yh [assignment][rows] half
void k_expert_gemm_gateup(int fmt, const uint8_t * wg, const void * auxg, const uint8_t * wu, const void * auxu, const __half * x,
                          __half * yh, int rows, int cols, const int * counts, const int * groups,
                          int capacity, int experts, int topk, cudaStream_t stream) {
    tqllm::require_mma("k_expert_gemm_gateup");
    if (!wg || !auxg || !wu || !auxu || !x || !yh || !counts || !groups || rows <= 0 || cols <= 0 ||
        cols % (fmt == 14 || fmt == 15 || fmt == 16 || fmt == 18 ? 128 : 256) || capacity <= 0 || capacity > 65535 * 64 || experts <= 0 || experts > 65535 || topk <= 0)
        throw std::invalid_argument("k_expert_gemm_gateup: invalid shape");
    const dim3 grid(unsigned((rows + 63) / 64), unsigned((capacity + 63) / 64), unsigned(experts));
    const auto * sg = static_cast<const __half2 *>(auxg); const auto * su = static_cast<const __half2 *>(auxu);
#define TQ_GU(F) u4h_gemm_k<F, true, __nv_bfloat16, true><<<grid, 256, 0, stream>>>(wg, sg, x, nullptr, rows, cols, capacity, rows, counts, groups, capacity, topk, false, wu, su, yh)
    switch (fmt) {
        case 1: TQ_GU(1); break;
        case 4: TQ_GU(4); break;
        case 5: TQ_GU(5); break;
        case 6: TQ_GU(6); break;
        case 7: TQ_GU(7); break;
        case 10: TQ_GU(10); break;
        case 13: TQ_GU(13); break;
        case 14: TQ_GU(14); break;
        case 15: TQ_GU(15); break;
        case 18: TQ_GU(18); break;
        default: throw std::invalid_argument("k_expert_gemm_gateup: unsupported format");
    }
#undef TQ_GU
}
} // namespace tqllm_cuda
