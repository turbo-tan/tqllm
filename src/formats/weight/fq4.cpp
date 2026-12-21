// GGML_FQ4 (type 325): fractional_q4 packed 4-bit weight format (group size 256, FP16 scale + FP16 offset).
// Repacks [rows, cols] into 16x32 mma.s8 register-aligned nibble tiles (`p`) + per-(row, 256) __half2(scale, offset) (`aux`).
#include "quant_kernels.cuh"
#include "weight_format.hpp"
#include "gguf.hpp"
#include "parallel_blocks.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace tqllm::formats {
namespace {

inline uint32_t pack_pair4(const uint8_t * lo, const uint8_t * hi) {
    const uint32_t q0 = lo ? (lo[0] & 0x0Fu) : 0u;
    const uint32_t q1 = lo ? (lo[0] >> 4)    : 0u;
    const uint32_t q2 = lo ? (lo[1] & 0x0Fu) : 0u;
    const uint32_t q3 = lo ? (lo[1] >> 4)    : 0u;
    const uint32_t p0 = hi ? (hi[0] & 0x0Fu) : 0u;
    const uint32_t p1 = hi ? (hi[0] >> 4)    : 0u;
    const uint32_t p2 = hi ? (hi[1] & 0x0Fu) : 0u;
    const uint32_t p3 = hi ? (hi[1] >> 4)    : 0u;
    return (q0 | (p0 << 4)) |
           ((q1 | (p1 << 4)) << 8) |
           ((q2 | (p2 << 4)) << 16) |
           ((q3 | (p3 << 4)) << 24);
}

void repack_fq4_tile(const char * raw, int rows, int cols, int rt, char * dst_w, char * dst_aux) {
    const int ng256 = cols >> 8;
    const int nb32 = cols >> 5;
    const size_t row_raw = size_t(ng256) * 132u;
    const int row0 = rt * 16;

    for (int grp = 0; grp < ng256; ++grp) {
        char * ad = dst_aux + (size_t(rt) * size_t(ng256) + size_t(grp)) * 64u;
        for (int g = 0; g < 8; ++g) {
            const int r_lo = row0 + g;
            const int r_hi = r_lo + 8;
            if (r_lo < rows) {
                std::memcpy(ad + size_t(g) * 8u, raw + size_t(r_lo) * row_raw + size_t(grp) * 132u, 4);
            } else {
                std::memset(ad + size_t(g) * 8u, 0, 4);
            }
            if (r_hi < rows) {
                std::memcpy(ad + size_t(g) * 8u + 4u, raw + size_t(r_hi) * row_raw + size_t(grp) * 132u, 4);
            } else {
                std::memset(ad + size_t(g) * 8u + 4u, 0, 4);
            }
        }
        for (int u = 0; u < 8; ++u) {
            const int b32 = grp * 8 + u;
            char * td = dst_w + (size_t(rt) * size_t(nb32) + size_t(b32)) * 256u;
            for (int lane = 0; lane < 32; ++lane) {
                const int g = lane >> 2;
                const int t = lane & 3;
                const int r_lo = row0 + g;
                const int r_hi = r_lo + 8;
                const uint8_t * s_lo = (r_lo < rows)
                    ? reinterpret_cast<const uint8_t *>(raw + size_t(r_lo) * row_raw + size_t(grp) * 132u + 4u + size_t(u) * 16u)
                    : nullptr;
                const uint8_t * s_hi = (r_hi < rows)
                    ? reinterpret_cast<const uint8_t *>(raw + size_t(r_hi) * row_raw + size_t(grp) * 132u + 4u + size_t(u) * 16u)
                    : nullptr;
                const uint32_t w_lo = pack_pair4(s_lo ? (s_lo + 2 * t) : nullptr, s_hi ? (s_hi + 2 * t) : nullptr);
                const uint32_t w_hi = pack_pair4(s_lo ? (s_lo + 8 + 2 * t) : nullptr, s_hi ? (s_hi + 8 + 2 * t) : nullptr);
                std::memcpy(td + size_t(lane) * 8u, &w_lo, 4);
                std::memcpy(td + size_t(lane) * 8u + 4u, &w_hi, 4);
            }
        }
    }
}

void repack_fq4_all(const char * raw, int rows, int cols, char * dst_w, char * dst_aux) {
    const int nt = (rows + 15) / 16;
    tqllm::parallel_blocks(nt, [&](int64_t rt) {
        repack_fq4_tile(raw, rows, cols, int(rt), dst_w, dst_aux);
    });
}

struct Fq4 final : WeightFormat {
    const char * name() const override { return "FQ4"; }
    Basis basis() const override { return Basis::Plain; }
    size_t row_bytes(int cols) const override { return (cols > 0 && (cols % 256) == 0) ? size_t(cols) / 2u : 0; }
    size_t aux_row_bytes(int cols) const override { return (cols > 0 && (cols % 256) == 0) ? size_t(cols >> 8) * 4u : 0; }
    int max_matvec_cols() const override { return 16; }
    int max_exact_cols() const override { return 16; }
    int max_batch_cols() const override { return 16; }
    int fused_gemm_cols() const override { return 256; }
    bool has_matvec_ld() const override { return true; }
    bool has_dequant_i8() const override { return true; }

    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t s) const override {
        tqllm::require_mma("FQ4 weights");
        if (rows <= 0 || cols <= 0 || (cols % 256) != 0) {
            throw std::runtime_error("FQ4: expected positive rows and cols % 256 == 0");
        }
        const int ng256 = cols >> 8;
        const size_t need_raw = size_t(rows) * size_t(ng256) * 132u;
        if (raw.size() != need_raw) {
            throw std::runtime_error("FQ4: tensor byte size does not match shape");
        }
        const int nt = (rows + 15) / 16;
        const int rows_pad = nt * 16;
        std::vector<char> w(size_t(rows_pad) * size_t(cols >> 1));
        std::vector<char> a(size_t(rows_pad) * size_t(ng256) * 4u);
        repack_fq4_all(raw.data(), rows, cols, w.data(), a.data());
        tqllm_cuda::fq4_ensure_scratch(cols, 64, s);
        const void * p = up(w.data(), w.size());
        const void * aux = up(a.data(), a.size());
        return {p, GGML_FQ4, rows, cols, aux, this};
    }

    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        tqllm_cuda::fq4_matvec(m.p, m.aux, x, y, false, m.rows, m.cols, n, m.layout, s, 0);
    }

    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        if (ldy < m.rows) return false;
        tqllm_cuda::fq4_matvec(m.p, m.aux, x, y, false, m.rows, m.cols, n, m.layout, s, ldy);
        return true;
    }

    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        tqllm_cuda::fq4_matvec(m.p, m.aux, x, y, true, m.rows, m.cols, n, m.layout, s, 0);
    }

    bool gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        tqllm_cuda::fq4_gemm_h(m.p, m.aux, x, y, m.rows, m.cols, n, m.layout, s, 0);
        return true;
    }

    bool gemm_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        if (ldy < m.rows) return false;
        tqllm_cuda::fq4_gemm_h(m.p, m.aux, x, y, m.rows, m.cols, n, m.layout, s, ldy);
        return true;
    }

    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        tqllm_cuda::fq4_dequant_h(m.p, m.aux, out, m.rows, m.cols, s);
    }

    bool dequant_i8(const Mat & m, int8_t * w8, float * row_scale, cudaStream_t s) const override {
        tqllm_cuda::fq4_dequant_i8(m.p, m.aux, w8, row_scale, m.rows, m.cols, s);
        return true;
    }
};

}  // namespace

void register_fq4() {
    register_weight_format(GGML_FQ4, std::make_unique<Fq4>());
}

}  // namespace tqllm::formats
