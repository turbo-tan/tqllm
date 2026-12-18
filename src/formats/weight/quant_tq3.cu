#include "quant_common.cuh"

namespace {

using namespace tqllm_cuda;

#include "quant_tq3.inc"

} // namespace

namespace tqllm_cuda {

void tq3_repack(void * w, int64_t nblocks, cudaStream_t s) {
    tq3_repack_k<<<int((nblocks + 255) / 256), 256, 0, s>>>(static_cast<uint4 *>(w), nblocks);
}

void tq3_rotate_i8(const __nv_bfloat16 * x, int8_t * xq, float * xs, int k, cudaStream_t s) {
    const int nblk = k / 32;
    tq3_rotate_i8_k<<<(nblk * 32 + 255) / 256, 256, 0, s>>>(x, xq, xs, nblk);
}

void tq3_matvec_i8(const void * w, const int8_t * xq, const float * xs, __nv_bfloat16 * y, int rows, int k,
                   cudaStream_t s) {
    tqllm::require_mma("tq3_matvec_i8");
    static const Tq3Codebook8 cb = tq3_codebook_i8();
    constexpr int RPW = 2;
    tq3_matvec_i8_k<RPW><<<(rows + 8 * RPW - 1) / (8 * RPW), 256, 0, s>>>(
        static_cast<const uint4 *>(w), reinterpret_cast<const int4 *>(xq), xs, y, rows, k, cb.lo, cb.hi);
}

void tq3_rotate(const __nv_bfloat16 * x, float * xr, int k, int ncols, cudaStream_t s) {
    const int blocks = k / 32 * ncols;
    tq3_rotate_k<<<(blocks * 32 + 255) / 256, 256, 0, s>>>(x, xr, blocks);
}

void tq3_rotate_f32(const float * x, float * xr, int k, int ncols, cudaStream_t s) {
    if (!x || !xr || k <= 0 || k % 32 || ncols <= 0 || int64_t(k) * ncols > INT_MAX)
        throw std::invalid_argument("tq3_rotate_f32: invalid pointer or shape");
    const int blocks = k / 32 * ncols;
    tq3_rotate_f32_k<<<(int64_t(blocks) * 32 + 255) / 256, 256, 0, s>>>(x, xr, blocks);
}

void tq3_matvec_f32_raw(const void * w, const float * xr, float * y, int rows, int k, int ncols, cudaStream_t s) {
    if (!w || !xr || !y || rows <= 0 || k <= 0 || k % 32 || ncols <= 0 || ncols > 65535 ||
        int64_t(k) * ncols > INT_MAX || int64_t(rows) * ncols > INT_MAX)
        throw std::invalid_argument("tq3_matvec_f32_raw: invalid pointer or shape");
    tq3_matvec_f32_raw_k<false><<<dim3(unsigned(rows), unsigned(ncols)), 256, 0, s>>>(
        static_cast<const uint4 *>(w), xr, y, rows, k);
}

void tq3_matvec_f32_repacked(const void * w, const float * xr, float * y, int rows, int k, int ncols, cudaStream_t s) {
    if (!w || !xr || !y || rows <= 0 || k <= 0 || k % 32 || ncols <= 0 || ncols > 65535 ||
        int64_t(k) * ncols > INT_MAX || int64_t(rows) * ncols > INT_MAX)
        throw std::invalid_argument("tq3_matvec_f32_repacked: invalid pointer or shape");
    tq3_matvec_f32_raw_k<true><<<dim3(unsigned(rows), unsigned(ncols)), 256, 0, s>>>(
        static_cast<const uint4 *>(w), xr, y, rows, k);
}

void tq3_matvec(const void * w, const float * xr, __nv_bfloat16 * y, int rows, int k, int ncols, cudaStream_t s) {
    if (k % 32) throw std::invalid_argument("tq3_matvec: k must be a multiple of 32");
    if (ncols == 1) {
        constexpr int RPW = 4;
        tq3_matvec1_k<RPW><<<(rows + 8 * RPW - 1) / (8 * RPW), 256, 0, s>>>(static_cast<const uint4 *>(w), xr, y, rows, k);
        return;
    }
    switch (ncols) {
        case 2: return tq3_launch<2>(w, xr, y, rows, k, s);
        case 3: return tq3_launch<3>(w, xr, y, rows, k, s);
        case 4: return tq3_launch<4>(w, xr, y, rows, k, s);
        case 5: return tq3_launch<5>(w, xr, y, rows, k, s);
        case 6: return tq3_launch<6>(w, xr, y, rows, k, s);
        case 7: return tq3_launch<7>(w, xr, y, rows, k, s);
        case 8: return tq3_launch<8>(w, xr, y, rows, k, s);
        default: throw std::invalid_argument("tq3_matvec: 1..8 columns");
    }
}

void tq3_row(const void * w, int row, __nv_bfloat16 * y, int k, cudaStream_t s) {
    const int nblk = k / 32;
    tq3_row_k<<<(nblk + 7) / 8, 256, 0, s>>>(static_cast<const uint4 *>(w), row, y, nblk);
}

void add_sumsq(__nv_bfloat16 * x, const __nv_bfloat16 * y, float * partial, int k, cudaStream_t s) {
    add_sumsq_k<<<(k + 255) / 256, 256, 0, s>>>(x, y, partial, k);
}

void sumsq(const __nv_bfloat16 * x, float * partial, int k, cudaStream_t s) {
    sumsq_k<<<(k + 255) / 256, 256, 0, s>>>(x, partial, k);
}

void norm_rotate_i8(const __nv_bfloat16 * x, const float * w, const float * partial, float eps, int8_t * xq,
                    float * xs, int k, cudaStream_t s) {
    norm_rotate_i8_k<<<(k + 255) / 256, 256, 0, s>>>(x, w, partial, (k + 255) / 256, eps, xq, xs, k);
}

void argmax_big(const float * x, int n, uint32_t * out, void * scratch, cudaStream_t s) {
    constexpr int NB = 512;
    auto * pv = static_cast<float *>(scratch);
    auto * pi = reinterpret_cast<uint32_t *>(pv + 1024);
    argmax1_k<<<NB, 256, 0, s>>>(x, n, pv, pi);
    argmax2_k<<<1, 32, 0, s>>>(pv, pi, NB, out);
}

void tq3_rotate_h(const __nv_bfloat16 * x, __half * xh, int k, int ncols, cudaStream_t s) {
    const int blocks = k / 32 * ncols;
    tq3_rotate_h_k<<<(blocks * 32 + 255) / 256, 256, 0, s>>>(x, xh, blocks);
}

void norm_rotate_h(const __nv_bfloat16 * x, const float * w, const float * partial, float eps, __half * xh, int k,
                   int ncols, cudaStream_t s) {
    norm_rotate_h_k<<<dim3((k + 255) / 256, ncols), 256, 0, s>>>(x, w, partial, (k + 255) / 256, eps, xh, k);
}

void tq3_matvec_h_variant(const void * w, const __half * xh, __nv_bfloat16 * y, int rows, int k, int ncols, int variant,
                          cudaStream_t s) {
    tqllm::require_mma("tq3_matvec_h_variant");
    static const Tq3CodebookU cb = tq3_codebook_u8();
    const auto * wp = static_cast<const uint4 *>(w);
    if (ncols > 8) throw std::invalid_argument("tq3_matvec_h_variant: 1..8 columns");
    switch (variant) {
        case 1: tq3_matvec_p_k<1><<<(rows + 15) / 16, 256, 0, s>>>(wp, xh, y, rows, k, ncols, cb.lo, cb.hi); break;
        case 2: tq3_matvec_p_k<2><<<(rows + 31) / 32, 256, 0, s>>>(wp, xh, y, rows, k, ncols, cb.lo, cb.hi); break;
        case 3: tq3_matvec_hw_k<1, 2><<<(rows + 31) / 32, 256, 0, s>>>(wp, xh, y, rows, k, ncols, cb.lo, cb.hi); break;
        case 4: tq3_matvec_hw_k<1, 4><<<(rows + 63) / 64, 256, 0, s>>>(wp, xh, y, rows, k, ncols, cb.lo, cb.hi); break;
        default:
            if (ncols != 8) throw std::invalid_argument("tq3_matvec_h_variant: default variant at 8 columns");
            tq3_matvec_h_k<8><<<(rows + 15) / 16, 256, 0, s>>>(wp, xh, y, rows, k, cb.lo, cb.hi);
    }
}

// 0 narrow, 1 / 2 prefetching with 1 / 2 row tiles, 3 / 4 row-tiled x2 / x4.
static std::mutex & tq3_tuned_mutex() {
    static std::mutex mu;
    return mu;
}

static std::map<std::tuple<int, int, int>, int> & tq3_tuned() {
    static std::map<std::tuple<int, int, int>, int> m;
    return m;
}

void tq3_tune(const void * w, int rows, int k, cudaStream_t s) {
    if (!tqllm::has_mma_m16n8()) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); dev = 0; }
    {
        std::lock_guard<std::mutex> lk(tq3_tuned_mutex());
        if (tq3_tuned().count({dev, rows, k})) return;
    }
    if (!tune_pointer_ok(w)) return;
    __half * x = nullptr;
    __nv_bfloat16 * y = nullptr;
    tune_scratch(&x, size_t(8) * k * 2, &y, size_t(8) * rows * 2, "tq3_tune");
    cudaMemsetAsync(x, 0, size_t(8) * k * 2, s);
    int best = 0;
    float best_ms = 1e30f;
    for (int v : {0, 1, 2, 3, 4}) {
        for (int i = 0; i < 3; ++i) tq3_matvec_h_variant(w, x, y, rows, k, 8, v, s);  // warm-up (clocks)
        const float ms = timed_cold([&] { tq3_matvec_h_variant(w, x, y, rows, k, 8, v, s); }, 12, s);
        if (ms < best_ms * 0.98f) best_ms = ms, best = v;  // keep the lower variant unless clearly faster
    }
    tune_done(x, y, "tq3_tune");
    {
        std::lock_guard<std::mutex> lk(tq3_tuned_mutex());
        tq3_tuned()[{dev, rows, k}] = best;
    }
    if (tqllm::debug_on("tune")) std::fprintf(stderr, "tq3_tune %d x %d -> variant %d (%.1f us)\n", rows, k, best, best_ms * 1000.f);
}

void tq3_matvec_h(const void * w, const __half * xh, __nv_bfloat16 * y, int rows, int k, int ncols, cudaStream_t s) {
    if (!tqllm::has_mma_m16n8()) throw std::runtime_error("TQ3_4S (tq3_matvec_h) has no kernel for GPUs below sm_80");
    static const Tq3CodebookU cb = tq3_codebook_u8();
    const auto * wp = static_cast<const uint4 *>(w);
    const int grid = (rows + 15) / 16;
    if (ncols <= 8) {  // tuned shape
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); dev = 0; }
        int variant = -1;
        {
            std::lock_guard<std::mutex> lk(tq3_tuned_mutex());
            const auto it = tq3_tuned().find({dev, rows, k});
            if (it != tq3_tuned().end()) variant = it->second;
        }
        if (variant >= 0 && (variant != 0 || ncols == 8)) {
            tq3_matvec_h_variant(w, xh, y, rows, k, ncols, variant, s);
            return;
        }
    }
    // long-K matrices (FFN down) take the prefetching kernel with 2 row tiles per CTA
    // (ncu, base clocks, 27B verify: 5120 x 17408 at 8 columns 72.4 -> 62.3 us)
    if (k >= 12288 && ncols <= 8) {
        tq3_matvec_p_k<2><<<(rows + 31) / 32, 256, 0, s>>>(wp, xh, y, rows, k, ncols, cb.lo, cb.hi);
        return;
    }
    switch (ncols) {
        case 1: tq3_matvec_h_k<1><<<grid, 256, 0, s>>>(wp, xh, y, rows, k, cb.lo, cb.hi); break;
        case 2: tq3_matvec_h_k<2><<<grid, 256, 0, s>>>(wp, xh, y, rows, k, cb.lo, cb.hi); break;
        case 3: tq3_matvec_h_k<3><<<grid, 256, 0, s>>>(wp, xh, y, rows, k, cb.lo, cb.hi); break;
        case 4: tq3_matvec_h_k<4><<<grid, 256, 0, s>>>(wp, xh, y, rows, k, cb.lo, cb.hi); break;
        case 5: tq3_matvec_h_k<5><<<grid, 256, 0, s>>>(wp, xh, y, rows, k, cb.lo, cb.hi); break;
        case 6: tq3_matvec_h_k<6><<<grid, 256, 0, s>>>(wp, xh, y, rows, k, cb.lo, cb.hi); break;
        case 7: tq3_matvec_h_k<7><<<grid, 256, 0, s>>>(wp, xh, y, rows, k, cb.lo, cb.hi); break;
        case 8: tq3_matvec_h_k<8><<<grid, 256, 0, s>>>(wp, xh, y, rows, k, cb.lo, cb.hi); break;
        case 9: tq3_matvec_h_k<9><<<grid, 256, 0, s>>>(wp, xh, y, rows, k, cb.lo, cb.hi); break;
        case 10: tq3_matvec_h_k<10><<<grid, 256, 0, s>>>(wp, xh, y, rows, k, cb.lo, cb.hi); break;
        case 11: tq3_matvec_h_k<11><<<grid, 256, 0, s>>>(wp, xh, y, rows, k, cb.lo, cb.hi); break;
        case 12: tq3_matvec_h_k<12><<<grid, 256, 0, s>>>(wp, xh, y, rows, k, cb.lo, cb.hi); break;
        default:
            if (ncols > 12 && ncols <= 32) {
                auto go = [&](auto nt_c) {  // 2 row tiles per CTA
                    constexpr int NT = decltype(nt_c)::value;
                    tq3_matvec_pw_k<NT, 2><<<(rows + 31) / 32, 256, 0, s>>>(wp, xh, y, rows, k, ncols, cb.lo, cb.hi);
                };
                if (ncols <= 16) go(std::integral_constant<int, 2>{});
                else if (ncols <= 24) go(std::integral_constant<int, 3>{});
                else go(std::integral_constant<int, 4>{});
            }
            else throw std::invalid_argument("tq3_matvec_h: 1..32 columns");
    }
}

void argmax_cols(const float * x, int len, int ncols, uint32_t * out, void * scratch, cudaStream_t s) {
    constexpr int NB = 128;  // scratch: ncols * NB (value, index) pairs
    auto * pv = static_cast<float *>(scratch);
    auto * pi = reinterpret_cast<uint32_t *>(pv + ncols * NB);
    argmax_cols1_k<<<dim3(NB, ncols), 256, 0, s>>>(x, len, pv, pi, NB);
    argmax_cols2_k<<<ncols, 32, 0, s>>>(pv, pi, NB, out);
}

void embed_multi_tq3(const void * w, const uint32_t * dtok, int n, __nv_bfloat16 * y, int k, cudaStream_t s) {
    const int nblk = k / 32;
    tq3_row_k<<<dim3((nblk + 7) / 8, n), 256, 0, s>>>(static_cast<const uint4 *>(w), 0, y, nblk, dtok);
}

void tq3_gemm_h(const void * w, const __half * xh, __nv_bfloat16 * y, int rows, int k, int ncols, cudaStream_t s) {
    tqllm::require_mma("tq3_gemm_h");
    static const Tq3CodebookU cb = tq3_codebook_u8();
    const dim3 grid((rows + 63) / 64, (ncols + 63) / 64);
    tq3_gemm_h_k<true><<<grid, 256, 0, s>>>(static_cast<const uint4 *>(w), xh, y, rows, k, ncols, cb.lo, cb.hi);
}

void tq3_expert_matvec(const void * w, const __half * x, __nv_bfloat16 * y, int rows, int k,
                       const int * ids, int n, int topk, bool per_expert, cudaStream_t s) {
    tqllm::require_mma("tq3_expert_matvec");
    if (!w || !x || !y || !ids || rows <= 0 || k <= 0 || k % 32 || n <= 0 || topk <= 0 ||
        int64_t(n) * topk > 65535)
        throw std::invalid_argument("tq3_expert_matvec: invalid shape or pointer");
    static const Tq3CodebookU cb = tq3_codebook_u8();
    const dim3 grid((rows + 15) / 16, n * topk);
    tq3_matvec_h_k<1, true><<<grid, 256, 0, s>>>(static_cast<const uint4 *>(w), x, y, rows, k,
                                               cb.lo, cb.hi, ids, topk, per_expert);
}

void tq3_expert_gemm(const void * w, const __half * x, __nv_bfloat16 * y, int rows, int k,
                     const int * counts, const int * groups, int capacity, int experts,
                     int topk, bool per_expert, cudaStream_t s) {
    tqllm::require_mma("tq3_expert_gemm");
    if (!w || !x || !y || !counts || !groups || rows <= 0 || k <= 0 || k % 32 || capacity <= 0 ||
        experts <= 0 || experts > 65535 || topk <= 0 ||
        (int64_t(capacity) + 63) / 64 > 65535)
        throw std::invalid_argument("tq3_expert_gemm: invalid shape or pointer");
    static const Tq3CodebookU cb = tq3_codebook_u8();
    const dim3 grid((rows + 63) / 64, (capacity + 63) / 64, experts);
    tq3_gemm_h_k<true, true><<<grid, 256, 0, s>>>(static_cast<const uint4 *>(w), x, y, rows, k, capacity,
                                               cb.lo, cb.hi, counts, groups, capacity, topk, per_expert);
}

void tq3_dequant_h(const void * w, __half * out, int rows, int k, cudaStream_t s) {
    static const Tq3CodebookU cb = tq3_codebook_u8();
    const int64_t nb = int64_t(rows) * (k / 32);
    tq3_dequant_h_k<<<unsigned((nb + 255) / 256), 256, 0, s>>>(static_cast<const uint4 *>(w), out, nb, cb.lo, cb.hi);
}

} // namespace tqllm_cuda
