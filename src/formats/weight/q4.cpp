#include "parallel_blocks.hpp"
#include "matvec_rules.hpp"
#include "dequant.hpp"
#include "kpack.hpp"
#include "quant_kernels.cuh"
#include "nvfp4_mma_experts.cuh"
#include "device_caps.hpp"
#include "weight_format.hpp"
#include "debug.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace tqllm::formats {
template <class Repack>
inline bool pack_fixed_blocks(const char * raw, size_t raw_bytes, int rows, int cols,
                              void * dst_p, size_t dst_bytes, void * dst_aux, size_t aux_bytes,
                              int col_align, int blk_elems, size_t raw_blk, size_t w_blk, size_t aux_blk,
                              uint32_t out_id, const WeightFormat * out_fmt, Mat & out, Repack && repack) {
    if (!raw || !dst_p || !dst_aux || rows <= 0 || cols <= 0 || (cols % col_align) != 0) return false;
    const int64_t nb = int64_t(rows) * int64_t(cols) / blk_elems;
    const size_t max_blk = std::max({raw_blk, w_blk, aux_blk});
    if (nb <= 0 || max_blk == 0 || size_t(nb) > std::numeric_limits<size_t>::max() / max_blk) return false;
    if (raw_bytes != size_t(nb) * raw_blk || dst_bytes != size_t(nb) * w_blk || aux_bytes != size_t(nb) * aux_blk)
        return false;
    const auto * src = reinterpret_cast<const uint8_t *>(raw);
    auto * w = static_cast<uint8_t *>(dst_p);
    auto * a = static_cast<uint8_t *>(dst_aux);
    for (int64_t b = 0; b < nb; ++b)
        repack(src + size_t(b) * raw_blk, w + size_t(b) * w_blk, a + size_t(b) * aux_blk);
    out = {dst_p, out_id, rows, cols, dst_aux, out_fmt};
    return true;
}

inline bool dequant_rows_contiguous(const WeightFormat & wf, const Mat & m, __half * out,
                                    int row0, int nrows, cudaStream_t s) {
    if (!m.p || row0 < 0 || nrows <= 0 || row0 + nrows > m.rows) return false;
    const size_t rb = wf.row_bytes(m.cols);
    const size_t ab = wf.aux_row_bytes(m.cols);
    if (!rb || (m.aux && !ab)) return false;
    Mat sub = m;
    sub.p = static_cast<const uint8_t *>(m.p) + size_t(row0) * rb;
    sub.aux = m.aux ? (static_cast<const uint8_t *>(m.aux) + size_t(row0) * ab) : nullptr;
    sub.rows = nrows;
    wf.dequant_h(sub, out, s);
    return true;
}

namespace {
// Grouped-expert entry points of the u4h kernel family. `fmt` is the family index
// (0 u4h, 1 k4, 2 k3, 4 iq3, 5 iq3x, 6 k5, 7 k6, 8-12 UD types, 13 iq4n, 14 iq4l, 15 i8h) --
// the same index this format's dense gemm()/matvec() already pass, which is what keeps grouped
// output bit-identical to a row-sliced dense call (tests/moe_device.cu).
inline bool expert_gemm_u4h(int fmt, const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                            const int * counts, const int * groups, int capacity, int experts,
                            int topk, bool per_expert_input, cudaStream_t s) {
    tqllm_cuda::k_expert_gemm(fmt, static_cast<const uint8_t *>(m.p), m.aux, x, y, rows, m.cols,
                              counts, groups, capacity, experts, topk, per_expert_input, s);
    return true;
}
inline void expert_matvec_u4h(int fmt, const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                              const int * ids, int n, int topk, bool per_expert_input,
                              cudaStream_t s) {
    tqllm_cuda::k_expert_matvec(fmt, static_cast<const uint8_t *>(m.p), m.aux, x, y, rows, m.cols,
                                ids, n, topk, per_expert_input, s);
}
constexpr uint32_t ID_U4H = 1001, ID_W4S = 1002, ID_K4 = 1003, ID_K3 = 1004, /* 1005: retired IQ4 */ ID_IQ3 = 1006, ID_IQ3X = 1007,
                   ID_IQ4N = 1008, ID_IQ4L = 1009, ID_K5 = 1010, ID_K6 = 1011, ID_UDQ = 1012 /* 1012..1016: UD types, see Udq */,
 ID_U4HR = 1017, ID_NVF4 = 1018, ID_IQ1M = 1019, ID_U5H = 1021, ID_U5S = 1022;

// u4h (engine id 1001): 4-bit codes in 16-groups (element 4u + j -> byte (u / 2) * 4 + j, nibble u % 2),
// FP16 (scale, min) per 32. Produced from Q4_K (drafter) or non-uniform Q4_0.
struct U4h : WeightFormat {
    int max_exact_cols() const override { return 64; }
    const char * name() const override { return "U4H"; }
    bool expert_gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                     const int * counts, const int * groups, int capacity, int experts,
                     int topk, bool per_expert_input, cudaStream_t stream) const override {
        return expert_gemm_u4h(0, m, x, y, rows, counts, groups, capacity, experts,
                               topk, per_expert_input, stream);
    }
    bool has_expert_matvec() const override { return true; }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                       const int * ids, int n, int topk, bool per_expert_input,
                       cudaStream_t stream) const override {
        expert_matvec_u4h(0, m, x, y, rows, ids, n, topk, per_expert_input, stream);
    }
    bool gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        return gemm_ld(m, x, y, n, m.rows, s);
    }
    bool gemm_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_gemm(0, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    int fused_gemm_cols() const override { return 640; }  // fused vs dequant + cuBLAS crossover (GB10 gemm-bench)
    size_t row_bytes(int cols) const override { return size_t(cols) / 2; }
    size_t aux_row_bytes(int cols) const override { return size_t(cols) / 32 * sizeof(__half2); }
    int max_batch_cols() const override { return 32; }
    Basis basis() const override { return Basis::Plain; }
    Mat load(const std::vector<char> &, int, int, const Upload &, cudaStream_t) const override {
        throw std::runtime_error("U4H is produced by other loaders");
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        tqllm_cuda::u4h_matvec_bf16(static_cast<const uint8_t *>(m.p), static_cast<const __half2 *>(m.aux), x, y, m.rows,
                                    m.cols, n, s);
    }
    bool has_matvec_ld() const override { return true; }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::u4h_matvec_bf16(static_cast<const uint8_t *>(m.p), static_cast<const __half2 *>(m.aux), x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        tqllm_cuda::u4h_matvec(static_cast<const uint8_t *>(m.p), static_cast<const __half2 *>(m.aux), x, y, m.rows, m.cols,
                               n, s);
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        tqllm_cuda::u4h_dequant_h(static_cast<const uint8_t *>(m.p), static_cast<const __half2 *>(m.aux), out, m.rows,
                                  m.cols, s);
    }
    int dequant_rows_h_align() const override { return 1; }
    bool dequant_rows_h(const Mat & m, __half * out, int row0, int nrows, cudaStream_t s) const override {
        return dequant_rows_contiguous(*this, m, out, row0, nrows, s);
    }
};

// K4 (engine id 1003): native Q4_K, u4h codes + the raw 16-byte Q4_K superblock header (d, dmin, 6-bit scales / mins)
// per 256 weights: 4.5 bpw on the device instead of u4h's 5.0.
struct K4 final : WeightFormat {
    int max_exact_cols() const override { return 64; }
    bool expert_gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                     const int * counts, const int * groups, int capacity, int experts,
                     int topk, bool per_expert_input, cudaStream_t stream) const override {
        tqllm_cuda::k_expert_gemm(1, static_cast<const uint8_t *>(m.p), m.aux, x, y, rows, m.cols,
                                 counts, groups, capacity, experts, topk, per_expert_input, stream);
        return true;
    }

    int u4h_id() const override { return 1; }
    bool has_expert_matvec() const override { return true; }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                       const int * ids, int n, int topk, bool per_expert_input, cudaStream_t stream) const override {
        tqllm_cuda::k_expert_matvec(1, static_cast<const uint8_t *>(m.p), m.aux, x, y,
                                   rows, m.cols, ids, n, topk, per_expert_input, stream);
    }

    const char * name() const override { return "K4"; }
    bool gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        return gemm_ld(m, x, y, n, m.rows, s);
    }
    bool gemm_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_gemm(1, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    int fused_gemm_cols() const override { return 640; }  // fused vs dequant + cuBLAS crossover (GB10 gemm-bench)
    int max_batch_cols() const override { return 32; }
    Basis basis() const override { return Basis::Plain; }
    size_t row_bytes(int cols) const override { return size_t(cols) / 2; }
    size_t aux_row_bytes(int cols) const override { return size_t(cols) / 256 * 16; }
    Mat load(const std::vector<char> &, int, int, const Upload &, cudaStream_t) const override {
        throw std::runtime_error("K4 is produced by the Q4_K loader");
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        tqllm_cuda::k4_matvec_bf16(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y, m.rows,
                                   m.cols, n, s);
    }
    bool has_matvec_ld() const override { return true; }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::k4_matvec_bf16(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        tqllm_cuda::k4_matvec(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y, m.rows, m.cols,
                              n, s);
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        tqllm_cuda::k4_dequant_h(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), out, m.rows,
                                 m.cols, s);
    }
    int dequant_rows_h_align() const override { return 1; }
    bool dequant_rows_h(const Mat & m, __half * out, int row0, int nrows, cudaStream_t s) const override {
        return dequant_rows_contiguous(*this, m, out, row0, nrows, s);
    }
};

// IQ3X (engine id 1007): native IQ3_XXS, per 32 weights 12 B (grid-index bytes + scale/sign word) + 4 B per 256 (d).
struct Iq3x final : WeightFormat {
    int max_exact_cols() const override { return 64; }
    int u4h_id() const override { return 5; }
    bool has_expert_matvec() const override { return true; }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                       const int * ids, int n, int topk, bool per_expert_input, cudaStream_t stream) const override {
        tqllm_cuda::k_expert_matvec(5, static_cast<const uint8_t *>(m.p), m.aux, x, y,
                                  rows, m.cols, ids, n, topk, per_expert_input, stream);
    }
    bool expert_gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                     const int * counts, const int * groups, int capacity, int experts,
                     int topk, bool per_expert_input, cudaStream_t stream) const override {
        tqllm_cuda::k_expert_gemm(5, static_cast<const uint8_t *>(m.p), m.aux, x, y,
                                rows, m.cols, counts, groups, capacity, experts, topk, per_expert_input, stream);
        return true;
    }
    const char * name() const override { return "IQ3X"; }
    bool gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        return gemm_ld(m, x, y, n, m.rows, s);
    }
    bool gemm_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_gemm(5, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    int fused_gemm_cols() const override { return 704; }  // fused vs dequant + cuBLAS crossover (GB10 gemm-bench)
    int max_batch_cols() const override { return 32; }
    Basis basis() const override { return Basis::Plain; }
    size_t row_bytes(int cols) const override { return size_t(cols) / 32 * 12; }
    size_t aux_row_bytes(int cols) const override { return size_t(cols) / 256 * 4; }
    Mat load(const std::vector<char> &, int, int, const Upload &, cudaStream_t) const override {
        throw std::runtime_error("IQ3X is produced by the IQ3_XXS loader");
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        tqllm_cuda::iq3x_matvec_bf16(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y, m.rows,
                                     m.cols, n, s);
    }
    bool has_matvec_ld() const override { return true; }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::iq3x_matvec_bf16(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        tqllm_cuda::iq3x_matvec(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y, m.rows,
                                m.cols, n, s);
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        tqllm_cuda::iq3x_dequant_h(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), out, m.rows,
                                   m.cols, s);
    }
    int dequant_rows_h_align() const override { return 1; }
    bool dequant_rows_h(const Mat & m, __half * out, int row0, int nrows, cudaStream_t s) const override {
        return dequant_rows_contiguous(*this, m, out, row0, nrows, s);
    }
};

// IQ3_XXS (GGUF 18) loader -> IQ3X: block d, qs[64], scales_and_signs[32] regrouped per 32 weights.
struct IQ3_XXS final : WeightFormat {
    const WeightFormat * iq3x;
    explicit IQ3_XXS(const WeightFormat * f) : iq3x(f) {}
    const char * name() const override { return "IQ3_XXS"; }
    Basis basis() const override { return Basis::Plain; }
    const WeightFormat * runtime_expert_format() const override { return iq3x; }
    int expert_kernel_id() const override { return iq3x->expert_kernel_id(); }
    int gemm_f32_id() const override { return iq3x->gemm_f32_id(); }
    size_t row_bytes(int cols) const override { return (cols > 0 && (cols % 256) == 0) ? iq3x->row_bytes(cols) : 0; }
    size_t aux_row_bytes(int cols) const override { return (cols > 0 && (cols % 256) == 0) ? iq3x->aux_row_bytes(cols) : 0; }
    bool has_load_into() const override { return true; }
    bool has_row_split_load_into() const override { return true; }
    static void repack_block(const uint8_t * blk, uint8_t * w, uint8_t * r) {
        for (int ib = 0; ib < 8; ++ib) {
            std::memcpy(w + ib * 12, blk + 2 + ib * 8, 8);
            std::memcpy(w + ib * 12 + 8, blk + 66 + ib * 4, 4);
        }
        std::memcpy(r, blk, 2);
        r[2] = 0;
        r[3] = 0;
    }
    bool load_into(const char * raw, size_t raw_bytes, int rows, int cols,
                   void * dst_p, size_t dst_bytes, void * dst_aux, size_t aux_bytes,
                   Mat & out) const override {
        return pack_fixed_blocks(raw, raw_bytes, rows, cols, dst_p, dst_bytes, dst_aux, aux_bytes,
                                 256, 256, 98u, 96u, 4u, ID_IQ3X, iq3x, out, repack_block);
    }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t s) const override {
        if (cols % 256) throw std::runtime_error("IQ3_XXS needs a multiple of 256 columns");
        const int64_t nb = int64_t(rows) * cols / 256;
        std::vector<uint8_t> w3(size_t(nb) * 96), rec(size_t(nb) * 4, 0);
        tqllm::parallel_blocks(nb, [&](int64_t b) {
            repack_block(reinterpret_cast<const uint8_t *>(raw.data()) + b * 98, w3.data() + b * 96, rec.data() + b * 4);
        });
        const void * p = up(w3.data(), w3.size());
        const void * a = up(rec.data(), rec.size());
        tqllm_cuda::iq3x_tune(static_cast<const uint8_t *>(p), static_cast<const uint8_t *>(a), rows, cols, s);
        return {p, ID_IQ3X, rows, cols, a, iq3x};
    }
    void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {
        throw std::runtime_error("IQ3_XXS is a loader; matrices run as IQ3X");
    }
    void dequant_h(const Mat &, __half *, cudaStream_t) const override {
        throw std::runtime_error("IQ3_XXS is a loader; matrices run as IQ3X");
    }
};

// IQ3 (engine id 1006): native IQ3_S, per 32 weights 12 B (grid-index low bytes, sign bytes) + per 256 a 16-byte record
// (d, qh[8], scales[4], pad): 3.5 bpw on the device.
struct Iq3 final : WeightFormat {
    int max_exact_cols() const override { return 64; }
    int u4h_id() const override { return 4; }
    bool has_expert_matvec() const override { return true; }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                       const int * ids, int n, int topk, bool per_expert_input, cudaStream_t stream) const override {
        tqllm_cuda::k_expert_matvec(4, static_cast<const uint8_t *>(m.p), m.aux, x, y,
                                  rows, m.cols, ids, n, topk, per_expert_input, stream);
    }
    bool expert_gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                     const int * counts, const int * groups, int capacity, int experts,
                     int topk, bool per_expert_input, cudaStream_t stream) const override {
        tqllm_cuda::k_expert_gemm(4, static_cast<const uint8_t *>(m.p), m.aux, x, y,
                                rows, m.cols, counts, groups, capacity, experts, topk, per_expert_input, stream);
        return true;
    }
    const char * name() const override { return "IQ3"; }
    bool gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        return gemm_ld(m, x, y, n, m.rows, s);
    }
    bool gemm_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_gemm(4, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    int fused_gemm_cols() const override { return 576; }  // fused vs dequant + cuBLAS crossover (GB10 gemm-bench)
    int max_batch_cols() const override { return 32; }
    Basis basis() const override { return Basis::Plain; }
    size_t row_bytes(int cols) const override { return size_t(cols) / 32 * 12; }
    size_t aux_row_bytes(int cols) const override { return size_t(cols) / 256 * 16; }
    Mat load(const std::vector<char> &, int, int, const Upload &, cudaStream_t) const override {
        throw std::runtime_error("IQ3 is produced by the IQ3_S loader");
    }
    // split-K or u4h kernel per shape: src/formats/weight/matvec_rules.hpp (bits 21)
    static tqllm_cuda::mvr::Pick pick(const Mat & m, int n) { return tqllm_cuda::mvr::choose(21, m.rows, m.cols, n); }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        if (const auto p = pick(m, n); p.kern == tqllm_cuda::mvr::Kern::Split16)
            tqllm_cuda::iq3_matvec_split_bf16(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y,
                                              m.rows, m.cols, n, p.pf, s);
        else
            tqllm_cuda::iq3_matvec_bf16(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y, m.rows,
                                        m.cols, n, s);
    }
    bool has_matvec_ld() const override { return true; }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        if (const auto p = pick(m, n); p.kern == tqllm_cuda::mvr::Kern::Split16)
            tqllm_cuda::iq3_matvec_split_bf16(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y,
                                              m.rows, m.cols, n, p.pf, s, ldy);
        else
            tqllm_cuda::iq3_matvec_bf16(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y, m.rows,
                                        m.cols, n, s, ldy);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        if (const auto p = pick(m, n); p.kern == tqllm_cuda::mvr::Kern::Split16)
            tqllm_cuda::iq3_matvec_split(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y,
                                         m.rows, m.cols, n, p.pf, s);
        else
            tqllm_cuda::iq3_matvec(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y, m.rows,
                                   m.cols, n, s);
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        tqllm_cuda::iq3_dequant_h(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), out, m.rows,
                                  m.cols, s);
    }
    int dequant_rows_h_align() const override { return 1; }
    bool dequant_rows_h(const Mat & m, __half * out, int row0, int nrows, cudaStream_t s) const override {
        return dequant_rows_contiguous(*this, m, out, row0, nrows, s);
    }
};

// IQ3_S (GGUF 21) loader -> IQ3: block d, qs[64], qh[8], signs[32], scales[4] regrouped per 32 weights.
struct IQ3_S final : WeightFormat {
    const WeightFormat * iq3;
    explicit IQ3_S(const WeightFormat * f) : iq3(f) {}
    const char * name() const override { return "IQ3_S"; }
    Basis basis() const override { return Basis::Plain; }
    const WeightFormat * runtime_expert_format() const override { return iq3; }
    int expert_kernel_id() const override { return iq3->expert_kernel_id(); }
    int gemm_f32_id() const override { return iq3->gemm_f32_id(); }
    size_t row_bytes(int cols) const override { return (cols > 0 && (cols % 256) == 0) ? iq3->row_bytes(cols) : 0; }
    size_t aux_row_bytes(int cols) const override { return (cols > 0 && (cols % 256) == 0) ? iq3->aux_row_bytes(cols) : 0; }
    bool has_load_into() const override { return true; }
    bool has_row_split_load_into() const override { return true; }
    static void repack_block(const uint8_t * blk, uint8_t * w, uint8_t * r) {
        for (int ib = 0; ib < 8; ++ib) {
            std::memcpy(w + ib * 12, blk + 2 + ib * 8, 8);
            std::memcpy(w + ib * 12 + 8, blk + 74 + ib * 4, 4);
        }
        std::memcpy(r, blk, 2);
        std::memcpy(r + 2, blk + 66, 8);
        std::memcpy(r + 10, blk + 106, 4);
        r[14] = 0;
        r[15] = 0;
    }
    bool load_into(const char * raw, size_t raw_bytes, int rows, int cols,
                   void * dst_p, size_t dst_bytes, void * dst_aux, size_t aux_bytes,
                   Mat & out) const override {
        return pack_fixed_blocks(raw, raw_bytes, rows, cols, dst_p, dst_bytes, dst_aux, aux_bytes,
                                 256, 256, 110u, 96u, 16u, ID_IQ3, iq3, out, repack_block);
    }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t s) const override {
        if (cols % 256) throw std::runtime_error("IQ3_S needs a multiple of 256 columns");
        const int64_t nb = int64_t(rows) * cols / 256;
        std::vector<uint8_t> w3(size_t(nb) * 96), rec(size_t(nb) * 16, 0);
        tqllm::parallel_blocks(nb, [&](int64_t b) {
            repack_block(reinterpret_cast<const uint8_t *>(raw.data()) + b * 110, w3.data() + b * 96, rec.data() + b * 16);
        });
        const void * p = up(w3.data(), w3.size());
        const void * a = up(rec.data(), rec.size());
        tqllm_cuda::iq3_tune(static_cast<const uint8_t *>(p), static_cast<const uint8_t *>(a), rows, cols, s);
        return {p, ID_IQ3, rows, cols, a, iq3};
    }
    void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {
        throw std::runtime_error("IQ3_S is a loader; matrices run as IQ3");
    }
    void dequant_h(const Mat &, __half *, cudaStream_t) const override {
        throw std::runtime_error("IQ3_S is a loader; matrices run as IQ3");
    }
};

// IQ4N (engine id 1008): IQ4_XS in natural nibble order (byte j of a 32-weight block = weights 2j, 2j + 1) + the
// unchanged 8-byte record per 256 weights (d, scales_h, scales_l), on the 16-row split-K kernel (<= 16 columns; wider
// batches dequantise to FP16). 4.25 bpw on the device, same as the file.
struct Iq4n final : WeightFormat {
    int max_exact_cols() const override { return 64; }
    int u4h_id() const override { return 13; }
    bool has_expert_matvec() const override { return true; }
    bool has_expert_matvec_dedup2_swiglu() const override {
        return tqllm::has_mma_m16n8() || tqllm_cuda::k_has_expert_matvec2_swiglu(13);
    }
    void expert_matvec_dedup2_swiglu(const Mat & g, const Mat & u, const __half * x, __half * ax, int rows,
                                     const int * dmap, int groups, cudaStream_t stream) const override {
        if (g.cols != u.cols) throw std::runtime_error("IQ4N: paired dedup experts need equal columns");
        tqllm_cuda::k_expert_matvec_dedup2_swiglu(13, static_cast<const uint8_t *>(g.p), g.aux,
                                                  static_cast<const uint8_t *>(u.p), u.aux, x, ax, rows, g.cols, dmap, groups, stream);
    }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                       const int * ids, int n, int topk, bool per_expert_input, cudaStream_t stream) const override {
        tqllm_cuda::k_expert_matvec(13, static_cast<const uint8_t *>(m.p), m.aux, x, y,
                                  rows, m.cols, ids, n, topk, per_expert_input, stream);
    }
    bool expert_gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                     const int * counts, const int * groups, int capacity, int experts,
                     int topk, bool per_expert_input, cudaStream_t stream) const override {
        tqllm_cuda::k_expert_gemm(13, static_cast<const uint8_t *>(m.p), m.aux, x, y,
                                rows, m.cols, counts, groups, capacity, experts, topk, per_expert_input, stream);
        return true;
    }
    const char * name() const override { return "IQ4N"; }
    bool gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        return gemm_ld(m, x, y, n, m.rows, s);
    }
    bool gemm_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_gemm(13, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    int fused_gemm_cols() const override { return 416; }  // fused vs dequant + cuBLAS crossover (GB10 gemm-bench)
    int max_batch_cols() const override { return 16; }
    Basis basis() const override { return Basis::Plain; }
    size_t row_bytes(int cols) const override { return size_t(cols) / 2; }
    size_t aux_row_bytes(int cols) const override { return size_t(cols) / 256 * 8; }
    Mat load(const std::vector<char> &, int, int, const Upload &, cudaStream_t) const override {
        throw std::runtime_error("IQ4N is produced by the IQ4_XS loader");
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_matvec_bf16(13, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s);
    }
    bool has_matvec_ld() const override { return true; }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_matvec_bf16(13, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_matvec_f32(13, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s);
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        tqllm_cuda::iq4n_dequant_h(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), out, m.rows,
                                   m.cols, s);
    }
    int dequant_rows_h_align() const override { return 1; }
    bool dequant_rows_h(const Mat & m, __half * out, int row0, int nrows, cudaStream_t s) const override {
        return dequant_rows_contiguous(*this, m, out, row0, nrows, s);
    }
    // int8 prefill: the int8 operand and row scales of dequant_h + int8_quant_rows in one pass over the 4-bit data
    static bool twopass() {
        static const bool v = tqllm::debug_on("iq4_i8_twopass");  // A/B: dequant_h + int8_quant_rows
        return v;
    }
    bool has_dequant_i8() const override { return !twopass(); }
    bool dequant_i8(const Mat & m, int8_t * w8, float * row_scale, cudaStream_t s) const override {
        if (twopass()) return false;
        tqllm_cuda::iq4n_dequant_i8(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), w8, row_scale,
                                    m.rows, m.cols, s);
        return true;
    }
    bool has_dequant_i8_cm() const override { return !twopass(); }
    bool dequant_i8_cm(const Mat & m, const float * col_mul, int8_t * w8, float * row_scale, cudaStream_t s) const override {
        if (twopass()) return false;
        tqllm_cuda::iq4n_dequant_i8(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), w8, row_scale,
                                    m.rows, m.cols, s, col_mul);
        return true;
    }
};

// IQ4L (engine id 1009): IQ4_NL in natural nibble order (16 B per 32 weights) + one FP16 scale per 32 weights (aux).
struct Iq4l final : WeightFormat {
    int max_exact_cols() const override { return 64; }
    int u4h_id() const override { return 14; }
    bool has_expert_matvec() const override { return true; }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                       const int * ids, int n, int topk, bool per_expert_input, cudaStream_t stream) const override {
        tqllm_cuda::k_expert_matvec(14, static_cast<const uint8_t *>(m.p), m.aux, x, y,
                                  rows, m.cols, ids, n, topk, per_expert_input, stream);
    }
    bool expert_gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                     const int * counts, const int * groups, int capacity, int experts,
                     int topk, bool per_expert_input, cudaStream_t stream) const override {
        tqllm_cuda::k_expert_gemm(14, static_cast<const uint8_t *>(m.p), m.aux, x, y,
                                rows, m.cols, counts, groups, capacity, experts, topk, per_expert_input, stream);
        return true;
    }
    const char * name() const override { return "IQ4L"; }
    bool gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        return gemm_ld(m, x, y, n, m.rows, s);
    }
    bool gemm_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_gemm(14, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    int fused_gemm_cols() const override { return 896; }  // fused vs dequant + cuBLAS crossover (GB10 gemm-bench)
    int max_batch_cols() const override { return 16; }
    Basis basis() const override { return Basis::Plain; }
    size_t row_bytes(int cols) const override { return size_t(cols) / 2; }
    size_t aux_row_bytes(int cols) const override { return size_t(cols) / 32 * 2; }
    Mat load(const std::vector<char> &, int, int, const Upload &, cudaStream_t) const override {
        throw std::runtime_error("IQ4L is produced by the IQ4_NL loader");
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_matvec_bf16(14, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s);
    }
    bool has_matvec_ld() const override { return true; }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_matvec_bf16(14, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_matvec_f32(14, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s);
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        tqllm_cuda::iq4l_dequant_h(static_cast<const uint8_t *>(m.p), static_cast<const __half *>(m.aux), out, m.rows,
                                   m.cols, s);
    }
    int dequant_rows_h_align() const override { return 1; }
    bool dequant_rows_h(const Mat & m, __half * out, int row0, int nrows, cudaStream_t s) const override {
        return dequant_rows_contiguous(*this, m, out, row0, nrows, s);
    }
};
// NVF4 (engine id 1018, u4h FMT 16): NVFP4 E2M1 nibbles in IQ4L's 32-weight blocks (16 B, low nibble = even weight); aux per
// row: the cols / 16 E4M3 group scales, then the row's F32 global scale (NVIDIA's bytes: 4.5 bits per weight with the codes).
// Experts and dense matrices (prefill through dequant_h).
struct Nvf4 final : WeightFormat {
    int max_exact_cols() const override { return 64; }
    int u4h_id() const override { return 16; }
    bool has_expert_matvec() const override { return true; }
    bool has_expert_matvec_dedup2_swiglu() const override { return tqllm::has_mma_m16n8(); }
    void expert_matvec_dedup2_swiglu(const Mat & g, const Mat & u, const __half * x, __half * ax, int rows,
                                     const int * dmap, int groups, cudaStream_t stream) const override {
        if (g.cols != u.cols) throw std::runtime_error("NVF4: paired dedup experts need equal columns");
        tqllm_cuda::k_expert_matvec_dedup2_swiglu(16, static_cast<const uint8_t *>(g.p), g.aux,
                                                  static_cast<const uint8_t *>(u.p), u.aux, x, ax, rows, g.cols, dmap, groups, stream);
    }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                       const int * ids, int n, int topk, bool per_expert_input, cudaStream_t stream) const override {
        tqllm_cuda::k_expert_matvec(16, static_cast<const uint8_t *>(m.p), m.aux, x, y, rows, m.cols, ids, n, topk, per_expert_input, stream);
    }
    bool expert_gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                     const int * counts, const int * groups, int capacity, int experts,
                     int topk, bool per_expert_input, cudaStream_t stream) const override {
        const bool tiled = tqllm_cuda::is_tiled_experts();
        if (tqllm::has_mma_m16n8() && (rows % 16) == 0 && (m.cols % (tiled ? 128 : 64)) == 0) {
            tqllm_cuda::nvfp4_fp16_grouped(static_cast<const uint8_t *>(m.p), m.aux, rows, m.cols, tiled, x, y,
                                           counts, groups, capacity, experts, topk, per_expert_input, stream);
            return true;
        }
        tqllm_cuda::k_expert_gemm(16, static_cast<const uint8_t *>(m.p), m.aux, x, y, rows, m.cols, counts, groups, capacity, experts,
                                  topk, per_expert_input, stream);
        return true;
    }
    const char * name() const override { return "NVF4"; }
    int max_matvec_cols() const override { return 24; }
    int fused_gemm_cols() const override { return 256; }
    bool gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override { return gemm_ld(m, x, y, n, m.rows, s); }
    bool gemm_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_gemm(16, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    int max_batch_cols() const override { return 24; }
    Basis basis() const override { return Basis::Plain; }
    size_t row_bytes(int cols) const override { return size_t(cols) / 2; }
    size_t aux_row_bytes(int cols) const override { return size_t(cols) / 16 + 4; }
    Mat load(const std::vector<char> &, int, int, const Upload &, cudaStream_t) const override {
        throw std::runtime_error("NVF4 is produced by the NVFP4G loader");
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_matvec_bf16(16, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s);
    }
    bool has_matvec_ld() const override { return true; }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_matvec_bf16(16, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_matvec_f32(16, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s);
    }
    // dense NVF4 matrices (modelopt shared expert, LM head): prefill through dequant + cuBLAS
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        tqllm_cuda::nvf4_dequant_h(static_cast<const uint8_t *>(m.p), m.aux, out, 0, m.rows, m.cols, s);
    }
    int dequant_rows_h_align() const override { return 1; }
    bool dequant_rows_h(const Mat & m, __half * out, int row0, int nrows, cudaStream_t s) const override {
        if (!m.p || row0 < 0 || nrows <= 0 || row0 + nrows > m.rows) return false;
        tqllm_cuda::nvf4_dequant_h(static_cast<const uint8_t *>(m.p), m.aux, out, row0, nrows, m.cols, s);
        return true;
    }
};
// NVFP4G (GGUF 323) loader -> NVF4: per 128 weights F32 global, 8 E4M3 group scales, 64 bytes of codes. The codes go as they are
// (four 32-weight blocks); the scales and the row's global (one per matrix in modelopt files) go to the aux row.
struct NVFP4G final : WeightFormat {
    const WeightFormat * nvf4;
    explicit NVFP4G(const WeightFormat * f) : nvf4(f) {}
    const char * name() const override { return "NVFP4G"; }
    Basis basis() const override { return Basis::Plain; }
    const WeightFormat * runtime_expert_format() const override { return nvf4; }
    int expert_kernel_id() const override { return nvf4->expert_kernel_id(); }
    int gemm_f32_id() const override { return nvf4->gemm_f32_id(); }
    size_t row_bytes(int cols) const override { return (cols > 0 && (cols % 128) == 0) ? nvf4->row_bytes(cols) : 0; }
    size_t aux_row_bytes(int cols) const override { return (cols > 0 && (cols % 128) == 0) ? nvf4->aux_row_bytes(cols) : 0; }
    bool has_load_into() const override { return true; }
    bool has_row_split_load_into() const override { return true; }
    static bool repack_row(const uint8_t * row, int nb, int cols, uint8_t * wr, uint8_t * ar) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = row + b * 76;
            if (b && std::memcmp(blk, row, 4) != 0) return false;
            std::memcpy(ar + b * 8, blk + 4, 8);
            std::memcpy(wr + b * 64, blk + 12, 64);
        }
        std::memcpy(ar + cols / 16, row, 4);
        return true;
    }
    bool load_into(const char * raw, size_t raw_bytes, int rows, int cols,
                   void * dst_p, size_t dst_bytes, void * dst_aux, size_t aux_bytes,
                   Mat & out) const override {
        if (!raw || !dst_p || !dst_aux || rows <= 0 || cols <= 0 || (cols % 128) != 0) return false;
        const int nb = cols / 128;
        const size_t ab = size_t(cols) / 16 + 4;
        if (raw_bytes != size_t(rows) * size_t(nb) * 76u ||
            dst_bytes != size_t(rows) * size_t(cols) / 2u ||
            aux_bytes != size_t(rows) * ab) return false;
        const auto * src = reinterpret_cast<const uint8_t *>(raw);
        auto * w = static_cast<uint8_t *>(dst_p);
        auto * a = static_cast<uint8_t *>(dst_aux);
        for (int r = 0; r < rows; ++r) {
            if (!repack_row(src + size_t(r) * size_t(nb) * 76u, nb, cols,
                            w + size_t(r) * size_t(cols) / 2u, a + size_t(r) * ab))
                return false;
        }
        out = {dst_p, ID_NVF4, rows, cols, dst_aux, nvf4};
        return true;
    }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t s) const override {
        if (cols % 128) throw std::runtime_error("NVFP4G needs a multiple of 128 columns");
        const int nb = cols / 128;
        if (int64_t(raw.size()) != int64_t(rows) * nb * 76) throw std::runtime_error("NVFP4G: tensor size does not match its shape");
        const size_t ab = size_t(cols) / 16 + 4;
        std::vector<uint8_t> w(size_t(rows) * cols / 2), a(size_t(rows) * ab);
        std::atomic<bool> mixed{false};
        tqllm::parallel_blocks(rows, [&](int64_t r) {
            if (!repack_row(reinterpret_cast<const uint8_t *>(raw.data()) + r * int64_t(nb) * 76, nb, cols,
                            w.data() + size_t(r) * size_t(cols) / 2, a.data() + size_t(r) * ab))
                mixed = true;
        });
        if (mixed) throw std::runtime_error("NVFP4G: a row has more than one global scale");
        const void * p = up(w.data(), w.size());
        const void * x = up(a.data(), a.size());
        tqllm_cuda::u4h_family_tune(16, static_cast<const uint8_t *>(p), x, rows, cols, s);
        return {p, ID_NVF4, rows, cols, x, nvf4};
    }
    void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {
        throw std::runtime_error("NVFP4G is a loader; matrices run as NVF4");
    }
    void dequant_h(const Mat &, __half *, cudaStream_t) const override {
        throw std::runtime_error("NVFP4G is a loader; matrices run as NVF4");
    }
};
// IQ4_NL (GGUF 20) loader -> IQ4L: block d, qs[16] (weight j low nibble of qs[j], weight 16 + j high nibble).
struct IQ4_NL final : WeightFormat {
    const WeightFormat * iq4l;
    explicit IQ4_NL(const WeightFormat * f) : iq4l(f) {}
    const char * name() const override { return "IQ4_NL"; }
    Basis basis() const override { return Basis::Plain; }
    const WeightFormat * runtime_expert_format() const override { return iq4l; }
    int expert_kernel_id() const override { return iq4l->expert_kernel_id(); }
    int gemm_f32_id() const override { return iq4l->gemm_f32_id(); }
    // IQ4L native layout applies only when cols % 128 == 0; narrower matrices fall back to Q8_0 in load().
    size_t row_bytes(int cols) const override { return (cols > 0 && (cols % 128) == 0) ? iq4l->row_bytes(cols) : 0; }
    size_t aux_row_bytes(int cols) const override { return (cols > 0 && (cols % 128) == 0) ? iq4l->aux_row_bytes(cols) : 0; }
    bool has_load_into() const override { return true; }
    bool has_row_split_load_into() const override { return true; }
    static void repack_block(const uint8_t * blk, uint8_t * w, uint8_t * d) {
        std::memcpy(d, blk, 2);
        const uint8_t * qs = blk + 2;
        auto q = [&](int e) { return e < 16 ? qs[e] & 0xF : qs[e - 16] >> 4; };
        for (int j = 0; j < 16; ++j) w[j] = uint8_t(q(2 * j) | (q(2 * j + 1) << 4));
    }
    bool load_into(const char * raw, size_t raw_bytes, int rows, int cols,
                   void * dst_p, size_t dst_bytes, void * dst_aux, size_t aux_bytes,
                   Mat & out) const override {
        return pack_fixed_blocks(raw, raw_bytes, rows, cols, dst_p, dst_bytes, dst_aux, aux_bytes,
                                 128, 32, 18u, 16u, 2u, ID_IQ4L, iq4l, out, repack_block);
    }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t s) const override {
        if (cols % 128) {  // the IQ4L kernels need 128-column rows: the same values as Q8_0 (block scale x int8 table value)
            if (cols % 32) throw std::runtime_error("IQ4_NL needs a multiple of 32 columns");
            static const int8_t kv[16] = {
#include "kvalues_iq4nl.inc"
            };
            const int64_t nb = int64_t(rows) * cols / 32;
            std::vector<char> q8(size_t(nb) * 34);
            tqllm::parallel_blocks(nb, [&](int64_t b) {
                const auto * blk = reinterpret_cast<const uint8_t *>(raw.data()) + b * 18;
                char * o = q8.data() + b * 34; std::memcpy(o, blk, 2);
                for (int j = 0; j < 16; ++j) { o[2 + j] = char(kv[blk[2 + j] & 0xF]); o[2 + 16 + j] = char(kv[blk[2 + j] >> 4]); }
            });
            const WeightFormat * q80 = weight_format(8);
            if (!q80) throw std::runtime_error("IQ4_NL: Q8_0 format not registered");
            return q80->load(q8, rows, cols, up, s);
        }
        const int64_t nb = int64_t(rows) * cols / 32;
        std::vector<uint8_t> w(size_t(nb) * 16);
        std::vector<uint16_t> d(static_cast<size_t>(nb));
        tqllm::parallel_blocks(nb, [&](int64_t b) {
            repack_block(reinterpret_cast<const uint8_t *>(raw.data()) + b * 18,
                         w.data() + size_t(b) * 16, reinterpret_cast<uint8_t *>(&d[size_t(b)]));
        });
        const void * p = up(w.data(), w.size());
        const void * a = up(d.data(), d.size() * 2);
        tqllm_cuda::u4h_family_tune(14, static_cast<const uint8_t *>(p), a, rows, cols, s);
        return {p, ID_IQ4L, rows, cols, a, iq4l};
    }
    void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {
        throw std::runtime_error("IQ4_NL is a loader; matrices run as IQ4L");
    }
    void dequant_h(const Mat &, __half *, cudaStream_t) const override {
        throw std::runtime_error("IQ4_NL is a loader; matrices run as IQ4L");
    }
};
// IQ4_XS (GGUF 23) loader -> IQ4N.
struct IQ4_XS final : WeightFormat {
    const WeightFormat * iq4n;
    explicit IQ4_XS(const WeightFormat * f) : iq4n(f) {}
    const char * name() const override { return "IQ4_XS"; }
    Basis basis() const override { return Basis::Plain; }
    const WeightFormat * runtime_expert_format() const override { return iq4n; }
    int expert_kernel_id() const override { return iq4n->expert_kernel_id(); }
    int gemm_f32_id() const override { return iq4n->gemm_f32_id(); }
    size_t row_bytes(int cols) const override { return (cols > 0 && (cols % 256) == 0) ? iq4n->row_bytes(cols) : 0; }
    size_t aux_row_bytes(int cols) const override { return (cols > 0 && (cols % 256) == 0) ? iq4n->aux_row_bytes(cols) : 0; }
    bool has_load_into() const override { return true; }
    bool has_row_split_load_into() const override { return true; }
    static void repack_block(const uint8_t * blk, uint8_t * w, uint8_t * r) {
        std::memcpy(r, blk, 8);
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t * qs = blk + 8 + ib * 16;
            auto q = [&](int e) { return e < 16 ? qs[e] & 0xF : qs[e - 16] >> 4; };
            for (int j = 0; j < 16; ++j) w[ib * 16 + j] = uint8_t(q(2 * j) | (q(2 * j + 1) << 4));
        }
    }
    bool load_into(const char * raw, size_t raw_bytes, int rows, int cols,
                   void * dst_p, size_t dst_bytes, void * dst_aux, size_t aux_bytes,
                   Mat & out) const override {
        return pack_fixed_blocks(raw, raw_bytes, rows, cols, dst_p, dst_bytes, dst_aux, aux_bytes,
                                 256, 256, 136u, 128u, 8u, ID_IQ4N, iq4n, out, repack_block);
    }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t s) const override {
        if (cols % 256) throw std::runtime_error("IQ4_XS needs a multiple of 256 columns");
        const int64_t nb = int64_t(rows) * cols / 256;
        // natural nibble order for the split-K kernel; the record stays as stored
        std::vector<uint8_t> w(size_t(nb) * 128), rec(size_t(nb) * 8);
        tqllm::parallel_blocks(nb, [&](int64_t b) {
            repack_block(reinterpret_cast<const uint8_t *>(raw.data()) + b * 136,
                         w.data() + size_t(b) * 128, rec.data() + b * 8);
        });
        const void * p = up(w.data(), w.size());
        const void * a = up(rec.data(), rec.size());
        tqllm_cuda::u4h_family_tune(13, static_cast<const uint8_t *>(p), a, rows, cols, s);
        return {p, ID_IQ4N, rows, cols, a, iq4n};
    }
    void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {
        throw std::runtime_error("IQ4_XS is a loader; matrices run as IQ4N");
    }
    void dequant_h(const Mat &, __half *, cudaStream_t) const override {
        throw std::runtime_error("IQ4_XS is a loader; matrices run as IQ4N");
    }
};

// K3 (engine id 1004): native Q3_K, 3-bit planes (12 B per 32 weights) + per 256 weights a 20-byte record (16 int8
// scales, FP16 d): 3.6 bpw on the device. Matvec / dequant: the u4h kernels with FMT 2.
struct K3 final : WeightFormat {
    int max_exact_cols() const override { return 64; }
    int expert_kernel_id() const override { return 2; }
    int gemm_f32_id() const override { return 2; }
    const char * name() const override { return "K3"; }
    bool expert_gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                     const int * counts, const int * groups, int capacity, int experts,
                     int topk, bool per_expert_input, cudaStream_t stream) const override {
        return expert_gemm_u4h(2, m, x, y, rows, counts, groups, capacity, experts,
                               topk, per_expert_input, stream);
    }
    bool has_expert_matvec() const override { return true; }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                       const int * ids, int n, int topk, bool per_expert_input,
                       cudaStream_t stream) const override {
        expert_matvec_u4h(2, m, x, y, rows, ids, n, topk, per_expert_input, stream);
    }
    // verify blocks (GLM-5.3-Flash Q3_K experts): one read of an expert for every row routed to it, per row the same
    // k split and reduction as expert_matvec (test-expert-dedup)
    bool has_expert_dedup() const override { return true; }
    void expert_matvec_dedup(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows, const int * dmap, int groups, cudaStream_t s) const override {
        tqllm_cuda::k_expert_matvec_dedup(2, static_cast<const uint8_t *>(m.p), m.aux, x, y, rows, m.cols, dmap, groups, s);
    }
    void expert_matvec_dedup2(const Mat & a, const Mat & b, const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows,
                              const int * dmap, int groups, cudaStream_t s) const override {
        if (a.cols != b.cols) throw std::runtime_error("K3: paired dedup experts need equal columns");
        tqllm_cuda::k_expert_matvec_dedup2(2, static_cast<const uint8_t *>(a.p), a.aux, static_cast<const uint8_t *>(b.p), b.aux, x, ya, yb,
                                           rows, a.cols, dmap, groups, s);
    }
    bool gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        return gemm_ld(m, x, y, n, m.rows, s);
    }
    bool gemm_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_gemm(2, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    int fused_gemm_cols() const override { return 576; }  // fused vs dequant + cuBLAS crossover (GB10 gemm-bench)
    int max_batch_cols() const override { return 32; }
    Basis basis() const override { return Basis::Plain; }
    size_t row_bytes(int cols) const override { return size_t(cols) / 32 * 12; }
    size_t aux_row_bytes(int cols) const override { return size_t(cols) / 256 * 20; }
    Mat load(const std::vector<char> &, int, int, const Upload &, cudaStream_t) const override {
        throw std::runtime_error("K3 is produced by the Q3_K loader");
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        tqllm_cuda::k3_matvec_bf16(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y, m.rows,
                                   m.cols, n, s);
    }
    bool has_matvec_ld() const override { return true; }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::k3_matvec_bf16(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        tqllm_cuda::k3_matvec(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y, m.rows, m.cols,
                              n, s);
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        tqllm_cuda::k3_dequant_h(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), out, m.rows,
                                 m.cols, s);
    }
    int dequant_rows_h_align() const override { return 1; }
    bool dequant_rows_h(const Mat & m, __half * out, int row0, int nrows, cudaStream_t s) const override {
        return dequant_rows_contiguous(*this, m, out, row0, nrows, s);
    }
};

// Q3_K (GGUF 11) loader -> K3: codes value + 4 regrouped into the K3 planes, scales and d copied.
struct Q3_K final : WeightFormat {
    const WeightFormat * k3;
    explicit Q3_K(const WeightFormat * f) : k3(f) {}
    const char * name() const override { return "Q3_K"; }
    Basis basis() const override { return Basis::Plain; }
    const WeightFormat * runtime_expert_format() const override { return k3; }
    int expert_kernel_id() const override { return k3->expert_kernel_id(); }
    int gemm_f32_id() const override { return k3->gemm_f32_id(); }
    size_t row_bytes(int cols) const override { return (cols > 0 && (cols % 256) == 0) ? k3->row_bytes(cols) : 0; }
    size_t aux_row_bytes(int cols) const override { return (cols > 0 && (cols % 256) == 0) ? k3->aux_row_bytes(cols) : 0; }
    bool has_load_into() const override { return true; }
    bool has_row_split_load_into() const override { return true; }
    static void repack_block(const uint8_t * blk, uint8_t * w3, uint8_t * r) {
        std::memset(w3, 0, 96);
        q3k_scales(blk + 96, reinterpret_cast<int8_t *>(r));
        std::memcpy(r + 16, blk + 108, 2);
        r[18] = 0;
        r[19] = 0;
        for (int e = 0; e < 256; ++e) {
            const int n = e / 128, j = (e % 128) / 32, w = e % 32;
            const int code = ((blk[32 + 32 * n + w] >> (2 * j)) & 3) | (((blk[w] >> (4 * n + j)) & 1) << 2);
            // code = Q3_K value + 4 (high bit set means value 0..3, clear means -4..-1)
            uint8_t * o = w3 + (e / 32) * 12;  // the 32-weight block's L0, L1, H words
            const int g = (e % 32) / 16, ei = e % 16, u = ei / 4, jj = ei % 4;
            o[g * 4 + jj] |= uint8_t((code & 3) << (2 * u));
            o[8 + jj] |= uint8_t((code >> 2) << (u + 4 * g));
        }
    }
    bool load_into(const char * raw, size_t raw_bytes, int rows, int cols,
                   void * dst_p, size_t dst_bytes, void * dst_aux, size_t aux_bytes,
                   Mat & out) const override {
        return pack_fixed_blocks(raw, raw_bytes, rows, cols, dst_p, dst_bytes, dst_aux, aux_bytes,
                                 256, 256, 110u, 96u, 20u, ID_K3, k3, out, repack_block);
    }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t s) const override {
        if (cols % 256) throw std::runtime_error("Q3_K needs a multiple of 256 columns");
        const int64_t nb = int64_t(rows) * cols / 256;
        std::vector<uint8_t> w3(size_t(nb) * 96, 0), rec(size_t(nb) * 20, 0);
        tqllm::parallel_blocks(nb, [&](int64_t b) {
            repack_block(reinterpret_cast<const uint8_t *>(raw.data()) + b * 110, w3.data() + b * 96, rec.data() + b * 20);
        });
        const void * p = up(w3.data(), w3.size());
        const void * a = up(rec.data(), rec.size());
        tqllm_cuda::k3_tune(static_cast<const uint8_t *>(p), static_cast<const uint8_t *>(a), rows, cols, s);
        return {p, ID_K3, rows, cols, a, k3};
    }
    void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {
        throw std::runtime_error("Q3_K is a loader; matrices run as K3");
    }
    void dequant_h(const Mat &, __half *, cudaStream_t) const override {
        throw std::runtime_error("Q3_K is a loader; matrices run as K3");
    }
};

// W4S (engine id 1002): symmetric 4-bit in the u4h code layout, FP16 scale per 128 (the W4A16 group-128 layout).
struct W4s final : WeightFormat {
    int max_exact_cols() const override { return 32; }
    const char * name() const override { return "W4S"; }
    size_t row_bytes(int cols) const override { return size_t(cols) / 2; }
    size_t aux_row_bytes(int cols) const override { return size_t(cols) / 128 * sizeof(__half); }
    Basis basis() const override { return Basis::Plain; }
    Mat load(const std::vector<char> &, int, int, const Upload &, cudaStream_t) const override {
        throw std::runtime_error("W4S is produced by the Q4_0 loader");
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        tqllm_cuda::w4s_matvec_bf16(static_cast<const uint8_t *>(m.p), static_cast<const __half *>(m.aux), x, y, m.rows,
                                    m.cols, n, s);
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        tqllm_cuda::w4s_matvec(static_cast<const uint8_t *>(m.p), static_cast<const __half *>(m.aux), x, y, m.rows, m.cols,
                               n, s);
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        tqllm_cuda::w4s_dequant_h(static_cast<const uint8_t *>(m.p), static_cast<const __half *>(m.aux), out, m.rows,
                                  m.cols, s);
    }
    int dequant_rows_h_align() const override { return 1; }
    bool dequant_rows_h(const Mat & m, __half * out, int row0, int nrows, cudaStream_t s) const override {
        return dequant_rows_contiguous(*this, m, out, row0, nrows, s);
    }
};

// Q4_0 (GGUF 2) loader: exact repack to W4S when the 4 blocks of every 128-group share d (W4A16 group 128), else
// to u4h (scale d, min -8 d per 32).
struct Q4_0 final : WeightFormat {
    const WeightFormat * w4s, * u4h;
    Q4_0(const WeightFormat * a, const WeightFormat * b) : w4s(a), u4h(b) {}
    const char * name() const override { return "Q4_0"; }
    Basis basis() const override { return Basis::Plain; }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const override {
        const int64_t nb = int64_t(rows) * cols / 32;
        std::vector<uint8_t> w4(size_t(nb) * 16, 0);
        std::vector<__half2> sm(static_cast<size_t>(nb));
        tqllm::parallel_blocks(nb, [&](int64_t b) {
            const auto * blk = reinterpret_cast<const uint8_t *>(raw.data()) + b * 18;
            __half hd;
            std::memcpy(&hd, blk, 2);
            const float d = __half2float(hd);
            sm[b] = __floats2half2_rn(d, -8.f * d);
            uint8_t * out = w4.data() + b * 16;
            for (int e = 0; e < 32; ++e) {
                const uint8_t q = e < 16 ? blk[2 + e] & 0xF : blk[2 + e - 16] >> 4;
                const int grp = e / 16, ei = e % 16, u = ei / 4, j = ei % 4;
                out[grp * 8 + (u / 2) * 4 + j] |= q << ((u % 2) * 4);
            }
        });
        bool g128 = cols % 128 == 0;
        for (int64_t b = 0; g128 && b < nb; b += 4)
            for (int i = 1; i < 4; ++i) g128 = g128 && std::memcmp(raw.data() + b * 18, raw.data() + (b + i) * 18, 2) == 0;
        const void * p = up(w4.data(), w4.size());
        if (g128) {
            std::vector<__half> sc(static_cast<size_t>(nb / 4));
            for (int64_t b = 0; b < nb; b += 4) sc[b / 4] = __low2half(sm[b]);
            return {p, ID_W4S, rows, cols, up(sc.data(), sc.size() * sizeof(__half)), w4s};
        }
        return {p, ID_U4H, rows, cols, up(sm.data(), sm.size() * sizeof(__half2)), u4h};
    }
    void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {
        throw std::runtime_error("Q4_0 is a loader; matrices run as W4S or U4H");
    }
    void dequant_h(const Mat &, __half *, cudaStream_t) const override {
        throw std::runtime_error("Q4_0 is a loader; matrices run as W4S or U4H");
    }
};
// u4h matrices loaded from Q4_1 (an MLX affine 4-bit checkpoint's routed experts): the u4h kernels with the grouped
// expert paths on (kernel fmt 0). Kept apart from U4h so the drafters and dense matrices that load as U4h keep their paths.
struct U4hRouted final : U4h {
    int u4h_id() const override { return 0; }
};
// Q4_1 (GGUF 3) loader: exact repack to u4h (scale d, min m per 32), the layout of an MLX affine 4-bit group-32
// checkpoint converted without requantising.
struct Q4_1 final : WeightFormat {
    const WeightFormat * u4h;
    explicit Q4_1(const WeightFormat * b) : u4h(b) {}
    const char * name() const override { return "Q4_1"; }
    Basis basis() const override { return Basis::Plain; }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const override {
        const int64_t nb = int64_t(rows) * cols / 32;
        std::vector<uint8_t> w4(size_t(nb) * 16, 0);
        std::vector<__half2> sm(static_cast<size_t>(nb));
        tqllm::parallel_blocks(nb, [&](int64_t b) {
            const auto * blk = reinterpret_cast<const uint8_t *>(raw.data()) + b * 20;
            __half hd, hm;
            std::memcpy(&hd, blk, 2); std::memcpy(&hm, blk + 2, 2);
            sm[b] = __halves2half2(hd, hm);
            uint8_t * out = w4.data() + b * 16;
            for (int e = 0; e < 32; ++e) {
                const uint8_t q = e < 16 ? blk[4 + e] & 0xF : blk[4 + e - 16] >> 4;
                const int grp = e / 16, ei = e % 16, u = ei / 4, j = ei % 4;
                out[grp * 8 + (u / 2) * 4 + j] |= q << ((u % 2) * 4);
            }
        }, int64_t(1) << 18);  // an expert slice (51,200 blocks) repacks inline: the bank build runs experts in parallel already
        const void * p = up(w4.data(), w4.size());
        return {p, ID_U4HR, rows, cols, up(sm.data(), sm.size() * sizeof(__half2)), u4h};
    }
    void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {
        throw std::runtime_error("Q4_1 is a loader; matrices run as U4H");
    }
    void dequant_h(const Mat &, __half *, cudaStream_t) const override {
        throw std::runtime_error("Q4_1 is a loader; matrices run as U4H");
    }
};
// Q4_K (GGUF 12) loader -> K4: u4h-layout codes + the raw 16-byte superblock header.
struct Q4_K final : WeightFormat {
    const WeightFormat * k4;
    explicit Q4_K(const WeightFormat * c) : k4(c) {}
    const char * name() const override { return "Q4_K"; }
    Basis basis() const override { return Basis::Plain; }
    const WeightFormat * runtime_expert_format() const override { return k4; }
    int expert_kernel_id() const override { return k4->expert_kernel_id(); }
    int gemm_f32_id() const override { return k4->gemm_f32_id(); }
    size_t row_bytes(int cols) const override { return (cols > 0 && (cols % 256) == 0) ? k4->row_bytes(cols) : 0; }
    size_t aux_row_bytes(int cols) const override { return (cols > 0 && (cols % 256) == 0) ? k4->aux_row_bytes(cols) : 0; }
    bool has_load_into() const override { return true; }
    bool has_row_split_load_into() const override { return true; }
    bool load_into(const char * raw, size_t raw_bytes, int rows, int cols,
                   void * dst_p, size_t dst_bytes, void * dst_aux, size_t aux_bytes,
                   Mat & out) const override {
        return pack_fixed_blocks(raw, raw_bytes, rows, cols, dst_p, dst_bytes, dst_aux, aux_bytes,
                                 256, 256, 144u, 128u, 16u, ID_K4, k4, out, tqllm::kpack::q4k);
    }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t s) const override {
        if (cols % 256) throw std::runtime_error("Q4_K needs a multiple of 256 columns");
        const int64_t nb = int64_t(rows) * cols / 256;
        std::vector<uint8_t> w4(size_t(nb) * 128), kh(size_t(nb) * 16);
        tqllm::parallel_blocks(nb, [&](int64_t b) {
            tqllm::kpack::q4k(reinterpret_cast<const uint8_t *>(raw.data()) + b * 144, w4.data() + b * 128, kh.data() + b * 16);
        });
        const void * p = up(w4.data(), w4.size());
        const void * a = up(kh.data(), kh.size());
        tqllm_cuda::k4_tune(static_cast<const uint8_t *>(p), static_cast<const uint8_t *>(a), rows, cols, s);
        return {p, ID_K4, rows, cols, a, k4};
    }
    void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {
        throw std::runtime_error("Q4_K is a loader; matrices run as U4H");
    }
    void dequant_h(const Mat &, __half *, cudaStream_t) const override {
        throw std::runtime_error("Q4_K is a loader; matrices run as U4H");
    }
};
}  // namespace

// K6 (engine id 1011): native Q6_K. Per 32 weights 16 nibble bytes in K4 order + 2 words of 2-bit highs; aux = per 256
// weights the 20-byte K3 record (16 int8 scales, FP16 d); value d * scale * (code - 32).
struct K6 final : WeightFormat {
    int max_exact_cols() const override { return 64; }
    bool expert_gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                     const int * counts, const int * groups, int capacity, int experts,
                     int topk, bool per_expert_input, cudaStream_t stream) const override {
        tqllm_cuda::k_expert_gemm(7, static_cast<const uint8_t *>(m.p), m.aux, x, y, rows, m.cols,
                                 counts, groups, capacity, experts, topk, per_expert_input, stream);
        return true;
    }

    int u4h_id() const override { return 7; }
    bool has_expert_matvec() const override { return true; }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                       const int * ids, int n, int topk, bool per_expert_input, cudaStream_t stream) const override {
        tqllm_cuda::k_expert_matvec(7, static_cast<const uint8_t *>(m.p), m.aux, x, y,
                                   rows, m.cols, ids, n, topk, per_expert_input, stream);
    }

    const char * name() const override { return "K6"; }
    bool gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        return gemm_ld(m, x, y, n, m.rows, s);
    }
    bool gemm_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_gemm(7, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    int fused_gemm_cols() const override { return 256; }  // fused vs dequant + cuBLAS crossover (GB10 gemm-bench)
    int max_batch_cols() const override { return 32; }
    Basis basis() const override { return Basis::Plain; }
    size_t row_bytes(int cols) const override { return size_t(cols) / 32 * 24; }
    size_t aux_row_bytes(int cols) const override { return size_t(cols) / 256 * 20; }
    Mat load(const std::vector<char> &, int, int, const Upload &, cudaStream_t) const override {
        throw std::runtime_error("K6 is produced by the Q6_K loader");
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        tqllm_cuda::k6_matvec_bf16(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y, m.rows,
                                   m.cols, n, s);
    }
    bool has_matvec_ld() const override { return true; }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::k6_matvec_bf16(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        tqllm_cuda::k6_matvec(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y, m.rows, m.cols,
                              n, s);
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        tqllm_cuda::k6_dequant_h(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), out, m.rows,
                                 m.cols, s);
    }
    int dequant_rows_h_align() const override { return 1; }
    bool dequant_rows_h(const Mat & m, __half * out, int row0, int nrows, cudaStream_t s) const override {
        return dequant_rows_contiguous(*this, m, out, row0, nrows, s);
    }
};
// Q6_K (GGUF 14) loader -> K6: block ql[128], qh[64], scales[16], d; per 128 weights (h) element l + 32 q of ql / qh.
struct Q6_K final : WeightFormat {
    const WeightFormat * k6;
    explicit Q6_K(const WeightFormat * c) : k6(c) {}
    const char * name() const override { return "Q6_K"; }
    Basis basis() const override { return Basis::Plain; }
    const WeightFormat * runtime_expert_format() const override { return k6; }
    int expert_kernel_id() const override { return k6->expert_kernel_id(); }
    int gemm_f32_id() const override { return k6->gemm_f32_id(); }
    size_t row_bytes(int cols) const override { return (cols > 0 && (cols % 256) == 0) ? k6->row_bytes(cols) : 0; }
    size_t aux_row_bytes(int cols) const override { return (cols > 0 && (cols % 256) == 0) ? k6->aux_row_bytes(cols) : 0; }
    bool has_load_into() const override { return true; }
    bool has_row_split_load_into() const override { return true; }
    bool load_into(const char * raw, size_t raw_bytes, int rows, int cols,
                   void * dst_p, size_t dst_bytes, void * dst_aux, size_t aux_bytes,
                   Mat & out) const override {
        return pack_fixed_blocks(raw, raw_bytes, rows, cols, dst_p, dst_bytes, dst_aux, aux_bytes,
                                 256, 256, 210u, 192u, 20u, ID_K6, k6, out, tqllm::kpack::q6k);
    }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t s) const override {
        if (cols % 256) throw std::runtime_error("Q6_K needs a multiple of 256 columns");
        const int64_t nb = int64_t(rows) * cols / 256;
        std::vector<uint8_t> w6(size_t(nb) * 192), kr(size_t(nb) * 20);
        for (int64_t b = 0; b < nb; ++b)
            tqllm::kpack::q6k(reinterpret_cast<const uint8_t *>(raw.data()) + b * 210, w6.data() + size_t(b) * 192, kr.data() + b * 20);
        const void * p = up(w6.data(), w6.size());
        const void * a = up(kr.data(), kr.size());
        tqllm_cuda::k6_tune(static_cast<const uint8_t *>(p), static_cast<const uint8_t *>(a), rows, cols, s);
        return {p, ID_K6, rows, cols, a, k6};
    }
    void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {
        throw std::runtime_error("Q6_K is a loader; matrices run as K6");
    }
    void dequant_h(const Mat &, __half *, cudaStream_t) const override {
        throw std::runtime_error("Q6_K is a loader; matrices run as K6");
    }
};
// K5 (engine id 1010): native Q5_K. Per 32 weights 16 nibble bytes in K4 order + one word of high code bits; aux = the
// 16-byte Q5_K header (d, dmin, scales) per 256 weights per row.
struct K5 final : WeightFormat {
    int max_exact_cols() const override { return 64; }
    bool expert_gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                     const int * counts, const int * groups, int capacity, int experts,
                     int topk, bool per_expert_input, cudaStream_t stream) const override {
        tqllm_cuda::k_expert_gemm(6, static_cast<const uint8_t *>(m.p), m.aux, x, y, rows, m.cols,
                                 counts, groups, capacity, experts, topk, per_expert_input, stream);
        return true;
    }

    int u4h_id() const override { return 6; }
    bool has_expert_matvec() const override { return true; }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                       const int * ids, int n, int topk, bool per_expert_input, cudaStream_t stream) const override {
        tqllm_cuda::k_expert_matvec(6, static_cast<const uint8_t *>(m.p), m.aux, x, y,
                                   rows, m.cols, ids, n, topk, per_expert_input, stream);
    }

    const char * name() const override { return "K5"; }
    bool gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        return gemm_ld(m, x, y, n, m.rows, s);
    }
    bool gemm_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_gemm(6, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    int fused_gemm_cols() const override { return 352; }  // fused vs dequant + cuBLAS crossover (GB10 gemm-bench)
    int max_batch_cols() const override { return 32; }
    Basis basis() const override { return Basis::Plain; }
    size_t row_bytes(int cols) const override { return size_t(cols) / 32 * 20; }
    size_t aux_row_bytes(int cols) const override { return size_t(cols) / 256 * 16; }
    Mat load(const std::vector<char> &, int, int, const Upload &, cudaStream_t) const override {
        throw std::runtime_error("K5 is produced by the Q5_K loader");
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        tqllm_cuda::k5_matvec_bf16(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y, m.rows,
                                   m.cols, n, s);
    }
    bool has_matvec_ld() const override { return true; }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::k5_matvec_bf16(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        tqllm_cuda::k5_matvec(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y, m.rows, m.cols,
                              n, s);
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        tqllm_cuda::k5_dequant_h(static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), out, m.rows,
                                 m.cols, s);
    }
    int dequant_rows_h_align() const override { return 1; }
    bool dequant_rows_h(const Mat & m, __half * out, int row0, int nrows, cudaStream_t s) const override {
        return dequant_rows_contiguous(*this, m, out, row0, nrows, s);
    }
};

// K6 / K5 stored as 16-row x 4-block tiles (tile_dense): the base format's kernels with tiled loads, same bits
struct DenseTiled final : WeightFormat {
    int id; const char * nm; const WeightFormat * base;
    DenseTiled(int i, const char * n, const WeightFormat * b) : id(i), nm(n), base(b) {}
    const char * name() const override { return nm; }
    Basis basis() const override { return Basis::Plain; }
    int pair_matvec_id(bool & tiled) const override { tiled = true; return id; }
    int max_matvec_cols() const override { return base->max_matvec_cols(); }
    int max_exact_cols() const override { return base->max_exact_cols(); }
    int max_batch_cols() const override { return base->max_batch_cols(); }
    int fused_gemm_cols() const override { return base->fused_gemm_cols(); }
    Mat load(const std::vector<char> &, int, int, const Upload &, cudaStream_t) const override {
        throw std::runtime_error(std::string(nm) + " is produced by tile_dense");
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        tqllm_cuda::u4h_dense_tiled_matvec_bf16(id, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s);
    }
    bool has_matvec_ld() const override { return true; }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::u4h_dense_tiled_matvec_bf16(id, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        tqllm_cuda::u4h_dense_tiled_matvec_f32(id, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s);
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        tqllm_cuda::u4h_dense_tiled_dequant_h(id, static_cast<const uint8_t *>(m.p), m.aux, out, m.rows, m.cols, s);
    }
    int dequant_rows_h_align() const override { return 16; }
    bool dequant_rows_h(const Mat & m, __half * out, int row0, int nrows, cudaStream_t s) const override {
        if (!m.p || row0 < 0 || nrows <= 0 || row0 + nrows > m.rows || (row0 % 16) != 0 || (nrows % 16) != 0)
            return false;
        if (id == 16) {
            tqllm_cuda::nvf4_dequant_h(static_cast<const uint8_t *>(m.p), m.aux, out, row0, nrows, m.cols, s, true);
            return true;
        }
        const size_t rb = base->row_bytes(m.cols);
        const size_t ab = base->aux_row_bytes(m.cols);
        if (!rb || (m.aux && !ab)) return false;
        tqllm_cuda::u4h_dense_tiled_dequant_h(
            id, static_cast<const uint8_t *>(m.p) + size_t(row0) * rb,
            m.aux ? (static_cast<const uint8_t *>(m.aux) + size_t(row0) * ab) : nullptr,
            out, nrows, m.cols, s);
        return true;
    }
    bool gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override { return gemm_ld(m, x, y, n, m.rows, s); }
    bool gemm_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::u4h_dense_tiled_gemm(id, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    bool gemm_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        if (m.cols % 64) return false;
        return tqllm_cuda::u4h_dense_tiled_gemm_f32(id, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, m.rows);
    }
};
// U5H (engine id 1021, u4h FMT 19): native 5-bit per-32 affine format (16 B low-4-bit codes + 8 B (qh, FP16 (scale, min)) aux per 32).
// Split 16 B + 8 B layout enables 128-bit uint4 + 64-bit uint2 vectorized loads and 16-row x 4-block tiling on dense and MoE banks.
struct U5h final : WeightFormat {
    int max_exact_cols() const override { return 64; }
    int max_batch_cols() const override { return 32; }
    const char * name() const override { return "U5H"; }
    Basis basis() const override { return Basis::Plain; }
    int u4h_id() const override { return 19; }
    int fused_gemm_cols() const override { return 352; }
    size_t row_bytes(int cols) const override { return size_t(cols) / 32 * 16; }
    size_t aux_row_bytes(int cols) const override { return size_t(cols) / 32 * sizeof(uint2); }
    bool has_expert_matvec() const override { return true; }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                       const int * ids, int n, int topk, bool per_expert_input, cudaStream_t stream) const override {
        tqllm_cuda::k_expert_matvec(19, static_cast<const uint8_t *>(m.p), m.aux, x, y,
                                    rows, m.cols, ids, n, topk, per_expert_input, stream);
    }
    bool expert_gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                     const int * counts, const int * groups, int capacity, int experts,
                     int topk, bool per_expert_input, cudaStream_t stream) const override {
        if (m.cols % 64) return false;
        tqllm_cuda::k_expert_gemm(19, static_cast<const uint8_t *>(m.p), m.aux, x, y, rows, m.cols,
                                  counts, groups, capacity, experts, topk, per_expert_input, stream);
        return true;
    }
    Mat load(const std::vector<char> &, int, int, const Upload &, cudaStream_t) const override {
        throw std::runtime_error("U5H is produced by the Q5_0 / Q5_1 loaders");
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_matvec_bf16(19, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s);
    }
    bool has_matvec_ld() const override { return true; }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_matvec_bf16(19, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_matvec_f32(19, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s);
    }
    bool gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        return gemm_ld(m, x, y, n, m.rows, s);
    }
    bool gemm_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        if (!tqllm::has_mma_m16n8() || m.cols % 64) return false;
        tqllm_cuda::u4h_family_gemm(19, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        tqllm_cuda::u5h_dequant_h(static_cast<const uint8_t *>(m.p), m.aux, out, m.rows, m.cols, s);
    }
    int dequant_rows_h_align() const override { return 1; }
    bool dequant_rows_h(const Mat & m, __half * out, int row0, int nrows, cudaStream_t s) const override {
        return dequant_rows_contiguous(*this, m, out, row0, nrows, s);
    }
};

// U5S (engine id 1022, u4h FMT 20): compact 22 B/block symmetric Q5_0 format (16 B low-4-bit codes + per-row (uint32_t qh[nb], FP16 d[nb])).
// Saves 2 B/block (-8.33% weight DRAM traffic) vs U5H on Q5_0 matrices with cols % 64 == 0 while producing bit-identical FP16/MMA values.
struct U5s final : WeightFormat {
    int max_exact_cols() const override { return 64; }
    int max_batch_cols() const override { return 32; }
    const char * name() const override { return "U5S"; }
    Basis basis() const override { return Basis::Plain; }
    int u4h_id() const override { return 20; }
    int fused_gemm_cols() const override { return 352; }
    size_t row_bytes(int cols) const override { return size_t(cols) / 32 * 16; }
    size_t aux_row_bytes(int cols) const override { return size_t(cols) / 32 * 6; }
    bool has_expert_matvec() const override { return true; }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                       const int * ids, int n, int topk, bool per_expert_input, cudaStream_t stream) const override {
        tqllm_cuda::k_expert_matvec(20, static_cast<const uint8_t *>(m.p), m.aux, x, y,
                                    rows, m.cols, ids, n, topk, per_expert_input, stream);
    }
    bool expert_gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                     const int * counts, const int * groups, int capacity, int experts,
                     int topk, bool per_expert_input, cudaStream_t stream) const override {
        if (m.cols % 64) return false;
        tqllm_cuda::k_expert_gemm(20, static_cast<const uint8_t *>(m.p), m.aux, x, y, rows, m.cols,
                                  counts, groups, capacity, experts, topk, per_expert_input, stream);
        return true;
    }
    Mat load(const std::vector<char> &, int, int, const Upload &, cudaStream_t) const override {
        throw std::runtime_error("U5S is produced by the Q5_0 loader");
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_matvec_bf16(20, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s);
    }
    bool has_matvec_ld() const override { return true; }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_matvec_bf16(20, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_matvec_f32(20, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s);
    }
    bool gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        return gemm_ld(m, x, y, n, m.rows, s);
    }
    bool gemm_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        if (!tqllm::has_mma_m16n8() || m.cols % 64) return false;
        tqllm_cuda::u4h_family_gemm(20, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        tqllm_cuda::u5s_dequant_h(static_cast<const uint8_t *>(m.p), m.aux, out, m.rows, m.cols, s);
    }
    int dequant_rows_h_align() const override { return 1; }
    bool dequant_rows_h(const Mat & m, __half * out, int row0, int nrows, cudaStream_t s) const override {
        return dequant_rows_contiguous(*this, m, out, row0, nrows, s);
    }
};

// Q5_0 (GGUF 6) loader -> U5S (22 B/blk when cols % 64 == 0) or U5H: FP16 d, qh[4], qs[16]; value = (q - 16) * d.
struct Q5_0 final : WeightFormat {
    const WeightFormat * u5h;
    const WeightFormat * u5s;
    Q5_0(const WeightFormat * u, const WeightFormat * us) : u5h(u), u5s(us) {}
    const char * name() const override { return "Q5_0"; }
    Basis basis() const override { return Basis::Plain; }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t s) const override {
        const int64_t nb = int64_t(rows) * cols / 32;
        if (cols % 32 || raw.size() != size_t(nb) * 22) throw std::invalid_argument("Q5_0: invalid matrix shape or byte count");
        std::vector<uint8_t> w5(size_t(nb) * 16, 0);
        if ((cols % 64) == 0) {
            const int rnb = cols / 32;
            std::vector<uint8_t> aux(size_t(nb) * 6, 0);
            tqllm::parallel_blocks(nb, [&](int64_t b) {
                const auto * blk = reinterpret_cast<const uint8_t *>(raw.data()) + b * 22;
                const int64_t r = b / rnb;
                const int sb = int(b % rnb);
                uint8_t * r_aux = aux.data() + size_t(r) * rnb * 6;
                std::memcpy(r_aux + sb * 4, blk + 2, 4);
                std::memcpy(r_aux + rnb * 4 + sb * 2, blk, 2);
                uint8_t * out = w5.data() + size_t(b) * 16;
                for (int e = 0; e < 32; ++e) {
                    const uint8_t q = e < 16 ? (blk[6 + e] & 0xF) : (blk[6 + e - 16] >> 4);
                    const int grp = e / 16, ei = e % 16, u = ei / 4, j = ei % 4;
                    out[grp * 8 + (u / 2) * 4 + j] |= uint8_t(q << ((u % 2) * 4));
                }
            }, int64_t(1) << 18);
            const void * p = up(w5.data(), w5.size());
            const void * a = up(aux.data(), aux.size());
            tqllm_cuda::u4h_family_tune(20, static_cast<const uint8_t *>(p), a, rows, cols, s);
            return {p, ID_U5S, rows, cols, a, u5s};
        }
        std::vector<uint2> aux(static_cast<size_t>(nb));
        tqllm::parallel_blocks(nb, [&](int64_t b) {
            const auto * blk = reinterpret_cast<const uint8_t *>(raw.data()) + b * 22;
            __half hd;
            std::memcpy(&hd, blk, 2);
            const float d = __half2float(hd);
            const __half2 hsm = __floats2half2_rn(d, -16.f * d);
            uint2 qa{};
            std::memcpy(&qa.x, blk + 2, 4);
            std::memcpy(&qa.y, &hsm, 4);
            aux[static_cast<size_t>(b)] = qa;
            uint8_t * out = w5.data() + size_t(b) * 16;
            for (int e = 0; e < 32; ++e) {
                const uint8_t q = e < 16 ? (blk[6 + e] & 0xF) : (blk[6 + e - 16] >> 4);
                const int grp = e / 16, ei = e % 16, u = ei / 4, j = ei % 4;
                out[grp * 8 + (u / 2) * 4 + j] |= uint8_t(q << ((u % 2) * 4));
            }
        }, int64_t(1) << 18);
        const void * p = up(w5.data(), w5.size());
        const void * a = up(aux.data(), aux.size() * sizeof(uint2));
        if (cols % 64 == 0) tqllm_cuda::u4h_family_tune(19, static_cast<const uint8_t *>(p), a, rows, cols, s);
        return {p, ID_U5H, rows, cols, a, u5h};
    }
    void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {
        throw std::runtime_error("Q5_0 is a loader; matrices run as U5H");
    }
    void dequant_h(const Mat &, __half *, cudaStream_t) const override {
        throw std::runtime_error("Q5_0 is a loader; matrices run as U5H");
    }
};

// Q5_1 (GGUF 7) loader -> U5H: FP16 d, FP16 m, qh[4], qs[16]; value = q * d + m.
struct Q5_1 final : WeightFormat {
    const WeightFormat * u5h;
    explicit Q5_1(const WeightFormat * u) : u5h(u) {}
    const char * name() const override { return "Q5_1"; }
    Basis basis() const override { return Basis::Plain; }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t s) const override {
        const int64_t nb = int64_t(rows) * cols / 32;
        if (cols % 32 || raw.size() != size_t(nb) * 24) throw std::invalid_argument("Q5_1: invalid matrix shape or byte count");
        std::vector<uint8_t> w5(size_t(nb) * 16, 0);
        std::vector<uint2> aux(static_cast<size_t>(nb));
        tqllm::parallel_blocks(nb, [&](int64_t b) {
            const auto * blk = reinterpret_cast<const uint8_t *>(raw.data()) + b * 24;
            __half hd, hm;
            std::memcpy(&hd, blk, 2);
            std::memcpy(&hm, blk + 2, 2);
            const __half2 hsm = __halves2half2(hd, hm);
            uint2 qa{};
            std::memcpy(&qa.x, blk + 4, 4);
            std::memcpy(&qa.y, &hsm, 4);
            aux[static_cast<size_t>(b)] = qa;
            uint8_t * out = w5.data() + size_t(b) * 16;
            for (int e = 0; e < 32; ++e) {
                const uint8_t q = e < 16 ? (blk[8 + e] & 0xF) : (blk[8 + e - 16] >> 4);
                const int grp = e / 16, ei = e % 16, u = ei / 4, j = ei % 4;
                out[grp * 8 + (u / 2) * 4 + j] |= uint8_t(q << ((u % 2) * 4));
            }
        }, int64_t(1) << 18);
        const void * p = up(w5.data(), w5.size());
        const void * a = up(aux.data(), aux.size() * sizeof(uint2));
        if (cols % 64 == 0) tqllm_cuda::u4h_family_tune(19, static_cast<const uint8_t *>(p), a, rows, cols, s);
        return {p, ID_U5H, rows, cols, a, u5h};
    }
    void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {
        throw std::runtime_error("Q5_1 is a loader; matrices run as U5H");
    }
    void dequant_h(const Mat &, __half *, cudaStream_t) const override {
        throw std::runtime_error("Q5_1 is a loader; matrices run as U5H");
    }
};

// Q5_K (GGUF 13) loader -> K5: block d, dmin, scales[12], qh[32], qs[128]; element e: nibble of qs[(e / 64) * 32 + e % 32]
// (high nibble for the second 32), high bit qh[e % 32] >> (e / 32).
struct Q5_K final : WeightFormat {
    const WeightFormat * k5;
    explicit Q5_K(const WeightFormat * c) : k5(c) {}
    const char * name() const override { return "Q5_K"; }
    Basis basis() const override { return Basis::Plain; }
    const WeightFormat * runtime_expert_format() const override { return k5; }
    int expert_kernel_id() const override { return k5->expert_kernel_id(); }
    int gemm_f32_id() const override { return k5->gemm_f32_id(); }
    size_t row_bytes(int cols) const override { return (cols > 0 && (cols % 256) == 0) ? k5->row_bytes(cols) : 0; }
    size_t aux_row_bytes(int cols) const override { return (cols > 0 && (cols % 256) == 0) ? k5->aux_row_bytes(cols) : 0; }
    bool has_load_into() const override { return true; }
    bool has_row_split_load_into() const override { return true; }
    bool load_into(const char * raw, size_t raw_bytes, int rows, int cols,
                   void * dst_p, size_t dst_bytes, void * dst_aux, size_t aux_bytes,
                   Mat & out) const override {
        return pack_fixed_blocks(raw, raw_bytes, rows, cols, dst_p, dst_bytes, dst_aux, aux_bytes,
                                 256, 256, 176u, 160u, 16u, ID_K5, k5, out, tqllm::kpack::q5k);
    }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t s) const override {
        if (cols % 256) throw std::runtime_error("Q5_K needs a multiple of 256 columns");
        const int64_t nb = int64_t(rows) * cols / 256;
        std::vector<uint8_t> w5(size_t(nb) * 160), kh(size_t(nb) * 16);
        tqllm::parallel_blocks(nb, [&](int64_t b) {
            tqllm::kpack::q5k(reinterpret_cast<const uint8_t *>(raw.data()) + b * 176, w5.data() + size_t(b) * 160, kh.data() + b * 16);
        });
        const void * p = up(w5.data(), w5.size());
        const void * a = up(kh.data(), kh.size());
        tqllm_cuda::k5_tune(static_cast<const uint8_t *>(p), static_cast<const uint8_t *>(a), rows, cols, s);
        return {p, ID_K5, rows, cols, a, k5};
    }
    void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {
        throw std::runtime_error("Q5_K is a loader; matrices run as K5");
    }
    void dequant_h(const Mat &, __half *, cudaStream_t) const override {
        throw std::runtime_error("Q5_K is a loader; matrices run as K5");
    }
};
// UD low-bit types (engine ids 1012..1016, kernel fmt 8..12) on the u4h kernel: per 32 weights the GGUF block's code
// bytes, per row and 256 weights a record of its scalars (src/formats/weight/quant_kernels.cuh, udq_*).
struct Udq final : WeightFormat {
    int max_exact_cols() const override { return 64; }
    int u4h_id() const override { return fmt == 10 ? 10 : -1; }
    int expert_kernel_id() const override { return fmt; }  // expert_matvec / expert_gemm below run fmt
    int gemm_f32_id() const override { return fmt; }
    bool has_expert_matvec() const override { return true; }  // every UD format (grouped kernels cover u4h fmt 0..15)
    bool has_expert_matvec2() const override { return true; }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                       const int * ids, int n, int topk, bool per_expert_input, cudaStream_t stream) const override {
        tqllm_cuda::k_expert_matvec(fmt, static_cast<const uint8_t *>(m.p), m.aux, x, y,
                                  rows, m.cols, ids, n, topk, per_expert_input, stream);
    }
    // IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ1_M / Q2_K: the dedup kernels (one read of an expert's weights for all verify rows that route to
    // it); per row the same k split, MMA order and warp reduction as the per-assignment kernel, so the same output bits
    bool has_expert_dedup() const override { return (fmt >= 8 && fmt <= 12) || fmt == 17; }
    void expert_matvec_dedup(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows, const int * dmap, int groups, cudaStream_t s) const override {
        tqllm_cuda::k_expert_matvec_dedup(fmt, static_cast<const uint8_t *>(m.p), m.aux, x, y, rows, m.cols, dmap, groups, s);
    }
    void expert_matvec_dedup2(const Mat & a, const Mat & b, const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows,
                              const int * dmap, int groups, cudaStream_t s) const override {
        if (a.cols != b.cols) throw std::runtime_error(std::string(nm) + ": paired dedup experts need equal columns");
        tqllm_cuda::k_expert_matvec_dedup2(fmt, static_cast<const uint8_t *>(a.p), a.aux, static_cast<const uint8_t *>(b.p), b.aux, x, ya, yb,
                                           rows, a.cols, dmap, groups, s);
    }
    bool expert_gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                     const int * counts, const int * groups, int capacity, int experts,
                     int topk, bool per_expert_input, cudaStream_t stream) const override {
        tqllm_cuda::k_expert_gemm(fmt, static_cast<const uint8_t *>(m.p), m.aux, x, y,
                                rows, m.cols, counts, groups, capacity, experts, topk, per_expert_input, stream);
        return true;
    }
    const char * nm;
    int fmt, bpb, rb;
    Udq(const char * n, int f, int b, int r) : nm(n), fmt(f), bpb(b), rb(r) {}
    const char * name() const override { return nm; }
    bool gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        return gemm_ld(m, x, y, n, m.rows, s);
    }
    bool gemm_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::u4h_family_gemm(fmt, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, ldy);
        return true;
    }
    int fused_gemm_cols() const override {  // crossover vs dequant + cuBLAS (GB10 gemm-bench)
        return fmt == 8 ? 832 : (fmt == 9 || fmt == 12) ? 768 : fmt == 10 ? 576 : 384;
    }
    int max_batch_cols() const override { return 32; }
    Basis basis() const override { return Basis::Plain; }
    size_t row_bytes(int cols) const override { return size_t(cols) / 32 * bpb; }
    size_t aux_row_bytes(int cols) const override { return size_t(cols) / 256 * rb; }
    Mat load(const std::vector<char> &, int, int, const Upload &, cudaStream_t) const override {
        throw std::runtime_error(std::string(nm) + " is produced by its GGUF loader");
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        tqllm_cuda::udq_matvec_bf16(fmt, static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y, m.rows,
                                    m.cols, n, s);
    }
    bool has_matvec_ld() const override { return true; }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::udq_matvec_bf16(fmt, static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y, m.rows,
                                    m.cols, n, s, ldy);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        tqllm_cuda::udq_matvec(fmt, static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), x, y, m.rows,
                               m.cols, n, s);
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        tqllm_cuda::udq_dequant_h(fmt, static_cast<const uint8_t *>(m.p), static_cast<const uint8_t *>(m.aux), out, m.rows,
                                  m.cols, s);
    }
    int dequant_rows_h_align() const override { return 1; }
    bool dequant_rows_h(const Mat & m, __half * out, int row0, int nrows, cudaStream_t s) const override {
        return dequant_rows_contiguous(*this, m, out, row0, nrows, s);
    }
};
// GGUF loaders for the UD types: split each 256-weight block into per-32 code bytes and the record.
struct UdqLoader final : WeightFormat {
    const WeightFormat * fmt;
    const char * nm;
    uint32_t id;
    int gguf_type, block_bytes, bpb, rb;
    UdqLoader(const WeightFormat * f, const char * n, uint32_t i, int t, int bb, int b, int r)
        : fmt(f), nm(n), id(i), gguf_type(t), block_bytes(bb), bpb(b), rb(r) {}
    const char * name() const override { return nm; }
    Basis basis() const override { return Basis::Plain; }
    const WeightFormat * runtime_expert_format() const override { return fmt; }
    int expert_kernel_id() const override { return fmt->expert_kernel_id(); }
    int gemm_f32_id() const override { return fmt->gemm_f32_id(); }
    int pair_matvec_id(bool & tiled) const override { tiled = true; return id; }
    size_t row_bytes(int cols) const override { return (cols > 0 && (cols % 256) == 0) ? fmt->row_bytes(cols) : 0; }
    size_t aux_row_bytes(int cols) const override { return (cols > 0 && (cols % 256) == 0) ? fmt->aux_row_bytes(cols) : 0; }
    void repack_block(const uint8_t * blk, uint8_t * o, uint8_t * r) const {
        switch (gguf_type) {
            case 16:  // IQ2_XXS: d, qs[64] (8 bytes per 32)
                std::memcpy(r, blk, 2);
                r[2] = 0;
                r[3] = 0;
                std::memcpy(o, blk + 2, 64);
                break;
            case 17:  // IQ2_XS: d, qs[64] (8 bytes per 32), scales[8]
                std::memcpy(r, blk, 2);
                r[2] = 0;
                r[3] = 0;
                std::memcpy(r + 4, blk + 66, 8);
                std::memcpy(o, blk + 2, 64);
                break;
            case 22:  // IQ2_S: d, qs[32] grid low bytes, signs[32], qh[8], scales[8]
                std::memcpy(r, blk, 2);
                std::memcpy(r + 2, blk + 66, 16);
                r[18] = 0;
                r[19] = 0;
                for (int ib = 0; ib < 8; ++ib) {
                    std::memcpy(o + ib * 8, blk + 2 + ib * 4, 4);
                    std::memcpy(o + ib * 8 + 4, blk + 34 + ib * 4, 4);
                }
                break;
            case 19:  // IQ1_S: d, qs[32] (4 bytes per 32), qh[8] x uint16
                std::memcpy(r, blk, 2);
                std::memcpy(r + 2, blk + 34, 16);
                r[18] = 0;
                r[19] = 0;
                std::memcpy(o, blk + 2, 32);
                break;
            case 29:  // IQ1_M: qs[32], qh[16], scales[8] -> rec = qh[16] + scales[8]
                std::memcpy(o, blk, 32);
                std::memcpy(r, blk + 32, 16);
                std::memcpy(r + 16, blk + 48, 8);
                break;
            case 10:  // Q2_K: scales[16], qs[64], d, dmin; code of weight e: qs[(e / 128) * 32 + e % 32] >> 2 ((e % 128) / 32)
                std::memcpy(r, blk, 16);
                std::memcpy(r + 16, blk + 80, 4);
                std::memset(o, 0, 64);
                for (int e = 0; e < 256; ++e) {
                    const uint32_t q = (blk[16 + (e / 128) * 32 + e % 32] >> (2 * ((e % 128) / 32))) & 3;
                    const int word = (e / 32) * 2 + (e % 32) / 16, ei = e % 16;
                    o[word * 4 + (2 * ei) / 8] |= uint8_t(q << ((2 * ei) % 8));
                }
                break;
        }
    }
    bool has_load_into() const override { return true; }
    bool has_row_split_load_into() const override { return true; }
    int gpu_repack_kind() const override { return gguf_type == 19 ? 1 : gguf_type == 16 ? 2 : 0; }
    bool load_into(const char * raw, size_t raw_bytes, int rows, int cols,
                   void * dst_p, size_t dst_bytes, void * dst_aux, size_t aux_bytes,
                   Mat & out) const override {
        return pack_fixed_blocks(raw, raw_bytes, rows, cols, dst_p, dst_bytes, dst_aux, aux_bytes,
                                 256, 256, size_t(block_bytes), 8u * size_t(bpb), size_t(rb), id, fmt, out,
                                 [&](const uint8_t * s, uint8_t * w, uint8_t * r) { repack_block(s, w, r); });
    }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t s) const override {
        if (cols % 256) throw std::runtime_error(std::string(nm) + " needs a multiple of 256 columns");
        const int64_t nb = int64_t(rows) * cols / 256;
        std::vector<uint8_t> w(size_t(nb) * 8 * bpb, 0), rec(size_t(nb) * rb, 0);
        tqllm::parallel_blocks(nb, [&](int64_t b) {
            repack_block(reinterpret_cast<const uint8_t *>(raw.data()) + b * block_bytes,
                         w.data() + size_t(b) * 8 * bpb,
                         rec.data() + size_t(b) * rb);
        });
        const void * p = up(w.data(), w.size());
        const void * a = up(rec.data(), rec.size());
        tqllm_cuda::udq_tune(fmt->expert_kernel_id(), static_cast<const uint8_t *>(p), static_cast<const uint8_t *>(a), rows, cols, s);
        return {p, id, rows, cols, a, fmt};
    }
    void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {
        throw std::runtime_error(std::string(nm) + " is a loader");
    }
    void dequant_h(const Mat &, __half *, cudaStream_t) const override {
        throw std::runtime_error(std::string(nm) + " is a loader");
    }
};
void register_q4() {  // no weight_format() lookups here: registration runs inside the registry's call_once
    auto u4h = std::make_unique<U4h>();
    auto w4s = std::make_unique<W4s>();
    auto q40 = std::make_unique<Q4_0>(w4s.get(), u4h.get());
    auto u4hr = std::make_unique<U4hRouted>();
    auto q41 = std::make_unique<Q4_1>(u4hr.get());
    auto k4 = std::make_unique<K4>();
    auto k3 = std::make_unique<K3>();
    auto iq3 = std::make_unique<Iq3>();
    auto iq3x = std::make_unique<Iq3x>();
    auto iq3xxs = std::make_unique<IQ3_XXS>(iq3x.get());
    auto iq3s = std::make_unique<IQ3_S>(iq3.get());
    auto iq4n = std::make_unique<Iq4n>();
    auto iq4xs = std::make_unique<IQ4_XS>(iq4n.get());
    auto iq4l = std::make_unique<Iq4l>();
    auto iq4nl = std::make_unique<IQ4_NL>(iq4l.get());
    auto nvf4 = std::make_unique<Nvf4>();
    auto nvfp4g = std::make_unique<NVFP4G>(nvf4.get());
    auto q3k = std::make_unique<Q3_K>(k3.get());
    auto q4k = std::make_unique<Q4_K>(k4.get());
    auto k5 = std::make_unique<K5>();
    auto k6 = std::make_unique<K6>();
    auto q6k = std::make_unique<Q6_K>(k6.get());
    auto q5k = std::make_unique<Q5_K>(k5.get());
    auto u5h = std::make_unique<U5h>();
    auto u5s = std::make_unique<U5s>();
    auto q50 = std::make_unique<Q5_0>(u5h.get(), u5s.get());
    auto q51 = std::make_unique<Q5_1>(u5h.get());
    register_weight_format(ID_U4H, std::move(u4h));
    register_weight_format(ID_U4HR, std::move(u4hr));
    register_weight_format(ID_W4S, std::move(w4s));
    register_weight_format(ID_K4, std::move(k4));
    register_weight_format(ID_K3, std::move(k3));
    register_weight_format(ID_IQ4N, std::move(iq4n));
    register_weight_format(ID_IQ4L, std::move(iq4l));
    register_weight_format(ID_NVF4, std::move(nvf4));
    register_weight_format(323 /* GGML_NVFP4G */, std::move(nvfp4g));
    register_weight_format(ID_IQ3, std::move(iq3));
    register_weight_format(ID_IQ3X, std::move(iq3x));
    register_weight_format(18, std::move(iq3xxs));
    register_weight_format(21, std::move(iq3s));
    register_weight_format(23, std::move(iq4xs));
    register_weight_format(20, std::move(iq4nl));
    register_weight_format(11, std::move(q3k));
    register_weight_format(2, std::move(q40));
    register_weight_format(3, std::move(q41));
    register_weight_format(12, std::move(q4k));
    register_weight_format(ID_K5, std::move(k5));
    register_weight_format(13, std::move(q5k));
    register_weight_format(ID_K6, std::move(k6));
    register_weight_format(14, std::move(q6k));
    register_weight_format(ID_U5H, std::move(u5h));
    register_weight_format(ID_U5S, std::move(u5s));
    register_weight_format(6, std::move(q50));
    register_weight_format(7, std::move(q51));
    struct UdType { const char * fmt_name, * gguf_name; uint32_t engine_id; int gguf_type, block_bytes, bpb, rb, fmt; };
    static const UdType ud[] = {{"IQ2X", "IQ2_XXS", ID_UDQ + 0, 16, 66, 8, 4, 8},
                                {"IQ2W", "IQ2_XS", ID_UDQ + 1, 17, 74, 8, 12, 9},
                                {"IQ2S", "IQ2_S", ID_UDQ + 2, 22, 82, 8, 20, 10},
                                {"IQ1S", "IQ1_S", ID_UDQ + 3, 19, 50, 4, 20, 11},
                                {"K2", "Q2_K", ID_UDQ + 4, 10, 84, 8, 20, 12},
                                {"IQ1M", "IQ1_M", ID_IQ1M, 29, 56, 4, 24, 17}};
    for (const auto & t : ud) {
        auto f = std::make_unique<Udq>(t.fmt_name, t.fmt, t.bpb, t.rb);
        auto l = std::make_unique<UdqLoader>(f.get(), t.gguf_name, t.engine_id, t.gguf_type, t.block_bytes, t.bpb, t.rb);
        register_weight_format(t.engine_id, std::move(f));
        register_weight_format(uint32_t(t.gguf_type), std::move(l));
    }
}
}  // namespace tqllm::formats

namespace tqllm {
bool WeightFormat::expert_gemm_i8(const Mat & m, const int8_t * xq, const float * xs, const int16_t * xsum, __nv_bfloat16 * y, int rows,
                                   const int * counts, const int * groups, int capacity, int experts, int topk, bool per_expert_input,
                                   cudaStream_t stream, int mode) const {
    const int id = u4h_id();
    if (id != 1 && id != 4 && id != 5 && id != 6 && id != 7 && id != 10 && id != 13 && id != 14 && id != 15 && id != 18) return false;
    if (!tqllm::has_mma_m16n8()) return false;  // Volta: the FP16 grouped GEMM (k_expert_gemm, volta_expert.cu)
    tqllm_cuda::k_expert_gemm_i8(id, static_cast<const uint8_t *>(m.p), m.aux, xq, xs, xsum, y, rows, m.cols, counts, groups,
                                 capacity, experts, topk, per_expert_input, stream, mode);
    return true;
}
}  // namespace tqllm

namespace tqllm {
bool tile_dense(Mat & m, cudaStream_t s) {
    using formats::DenseTiled;
    static const DenseTiled k6t(7, "K6T", weight_format(formats::ID_K6)), k5t(6, "K5T", weight_format(formats::ID_K5)),
                            i8ht(15, "I8HT", weight_format(1000)), q8et(18, "Q8ET", weight_format(1020)),
                            u5ht(19, "U5HT", weight_format(formats::ID_U5H)), u5st(20, "U5ST", weight_format(formats::ID_U5S)),
                            nvf4t(16, "NVF4T", weight_format(formats::ID_NVF4));
    const DenseTiled * t = m.fmt == k6t.base ? &k6t : m.fmt == k5t.base ? &k5t : m.fmt == i8ht.base ? &i8ht
                         : m.fmt == q8et.base ? &q8et : m.fmt == u5ht.base ? &u5ht : m.fmt == u5st.base ? &u5st
                         : m.fmt == nvf4t.base ? &nvf4t : nullptr;
    if (!t || !m.p || m.rows % 16 || m.cols % 128 || !tqllm::has_mma_m16n8()) return false;  // the SIMT kernels read untiled rows
    tqllm_cuda::u4h_dense_tile(const_cast<void *>(m.p), t->id, m.rows, m.cols, s);
    tqllm_cuda::u4h_dense_tiled_tune(t->id, static_cast<const uint8_t *>(m.p), m.aux, m.rows, m.cols, s);
    // the tiles are in place before any other stream (a captured decode graph) reads the matrix
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) throw std::runtime_error(std::string("tile_dense: ") + cudaGetErrorString(e));
    m.fmt = t;
    return true;
}
}  // namespace tqllm
