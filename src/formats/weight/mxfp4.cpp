#include "quant_kernels.cuh"
#include "weight_format.hpp"
#include "gguf.hpp"
#include "parallel_blocks.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__x86_64__) && !defined(_MSC_VER)
#include <immintrin.h>
#endif

namespace tqllm::formats {
namespace {

// GGML_MXFP4 (type 39): per 32 weights = 1 B E8M0 scale + 16 B E2M1 nibbles (low = 0..15, high = 16..31).
// Stored on device as aligned 16-byte nibble blocks (`p`, rows * cols / 2) plus separate E8M0 scales (`aux`, rows * cols / 32).
void split_mxfp4_row(const char * src, int nb, char * wd, char * ad) {
    int b = 0;
    for (; b + 4 <= nb; b += 4) {
        const char * s0 = src + size_t(b) * 17u;
        const char sc[4] = {s0[0], s0[17], s0[34], s0[51]};
        std::memcpy(ad + b, sc, 4);
        char * w0 = wd + size_t(b) * 16u;
        std::memcpy(w0, s0 + 1, 16);
        std::memcpy(w0 + 16, s0 + 18, 16);
        std::memcpy(w0 + 32, s0 + 35, 16);
        std::memcpy(w0 + 48, s0 + 52, 16);
    }
    for (; b < nb; ++b) {
        const char * blk = src + size_t(b) * 17u;
        ad[b] = blk[0];
        std::memcpy(wd + size_t(b) * 16u, blk + 1, 16);
    }
}

#if defined(__x86_64__) && !defined(_MSC_VER)
__attribute__((target("avx2")))
void split_mxfp4_blocks_nt_avx2(const char * raw, int rows, int cols, char * dst_w, char * dst_aux) {
    const int nb = cols >> 5;
    const size_t row_raw = size_t(nb) * 17u;
    const size_t row_w = size_t(nb) * 16u;
    const size_t row_a = size_t(nb);
    const bool stream_w = ((reinterpret_cast<uintptr_t>(dst_w) & 31u) == 0) && ((row_w & 31u) == 0);
    if (!stream_w) {
        for (int r = 0; r < rows; ++r)
            split_mxfp4_row(raw + size_t(r) * row_raw, nb, dst_w + size_t(r) * row_w, dst_aux + size_t(r) * row_a);
        return;
    }
    for (int r = 0; r < rows; ++r) {
        const char * src = raw + size_t(r) * row_raw;
        char * wd = dst_w + size_t(r) * row_w;
        char * ad = dst_aux + size_t(r) * row_a;
        int b = 0;
        for (; b + 4 <= nb; b += 4) {
            const char * s0 = src + size_t(b) * 17u;
            const char sc[4] = {s0[0], s0[17], s0[34], s0[51]};
            std::memcpy(ad + b, sc, 4);
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(s0 + 1));
            const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(s0 + 18));
            const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(s0 + 35));
            const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(s0 + 52));
            char * w0 = wd + size_t(b) * 16u;
            _mm256_stream_si256(reinterpret_cast<__m256i *>(w0), _mm256_set_m128i(v1, v0));
            _mm256_stream_si256(reinterpret_cast<__m256i *>(w0 + 32), _mm256_set_m128i(v3, v2));
        }
        for (; b + 2 <= nb; b += 2) {
            const char * s0 = src + size_t(b) * 17u;
            ad[b] = s0[0];
            ad[b + 1] = s0[17];
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(s0 + 1));
            const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(s0 + 18));
            _mm256_stream_si256(reinterpret_cast<__m256i *>(wd + size_t(b) * 16u), _mm256_set_m128i(v1, v0));
        }
        for (; b < nb; ++b) {
            const char * blk = src + size_t(b) * 17u;
            ad[b] = blk[0];
            std::memcpy(wd + size_t(b) * 16u, blk + 1, 16);
        }
    }
    _mm_sfence();
}
#endif

void split_mxfp4_blocks(const char * raw, int rows, int cols, char * dst_w, char * dst_aux) {
    const int nb = cols >> 5;
    const size_t row_raw = size_t(nb) * 17u;
    const size_t row_w = size_t(nb) * 16u;
    const size_t row_a = size_t(nb);
    tqllm::parallel_blocks(rows, [&](int64_t r) {
        split_mxfp4_row(raw + size_t(r) * row_raw, nb, dst_w + size_t(r) * row_w, dst_aux + size_t(r) * row_a);
    });
}

void split_mxfp4_blocks_serial(const char * raw, int rows, int cols, char * dst_w, char * dst_aux) {
#if defined(__x86_64__) && !defined(_MSC_VER)
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx2 && size_t(rows) * size_t(cols >> 1) >= 65536u) {
        split_mxfp4_blocks_nt_avx2(raw, rows, cols, dst_w, dst_aux);
        return;
    }
#endif
    const int nb = cols >> 5;
    const size_t row_raw = size_t(nb) * 17u;
    const size_t row_w = size_t(nb) * 16u;
    const size_t row_a = size_t(nb);
    for (int r = 0; r < rows; ++r)
        split_mxfp4_row(raw + size_t(r) * row_raw, nb, dst_w + size_t(r) * row_w, dst_aux + size_t(r) * row_a);
}

struct Mxfp4 final : WeightFormat {
    const char * name() const override { return "MXFP4"; }
    Basis basis() const override { return Basis::Plain; }
    size_t row_bytes(int cols) const override { return (cols > 0 && (cols % 32) == 0) ? size_t(cols) / 2 : 0; }
    size_t aux_row_bytes(int cols) const override { return (cols > 0 && (cols % 32) == 0) ? size_t(cols) / 32 : 0; }
    bool has_load_into() const override { return true; }
    bool has_row_split_load_into() const override { return true; }
    void check_expert_support() const override { tqllm::require_bf16("MXFP4 weights"); }
    bool load_into(const char * raw, size_t raw_bytes, int rows, int cols,
                   void * dst, size_t dst_bytes, void * dst_aux, size_t dst_aux_bytes, Mat & out) const override {
        if (!raw || rows <= 0 || cols <= 0 || (cols % 32) != 0) return false;
        const size_t need_raw = size_t(rows) * size_t(cols >> 5) * 17u;
        const size_t need_w = size_t(rows) * size_t(cols >> 1);
        const size_t need_a = size_t(rows) * size_t(cols >> 5);
        if (raw_bytes != need_raw || !dst || !dst_aux || dst_bytes < need_w || dst_aux_bytes < need_a) return false;
        split_mxfp4_blocks_serial(raw, rows, cols, static_cast<char *>(dst), static_cast<char *>(dst_aux));
        out = {dst, GGML_MXFP4, rows, cols, dst_aux, this};
        return true;
    }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const override {
        tqllm::require_bf16("MXFP4 weights");
        if (rows <= 0 || cols <= 0 || (cols % 32) != 0)
            throw std::runtime_error("MXFP4: expected positive rows and cols % 32 == 0");
        const size_t need_raw = size_t(rows) * size_t(cols >> 5) * 17u;
        if (raw.size() != need_raw)
            throw std::runtime_error("MXFP4: tensor byte size does not match shape");
        std::vector<char> w(size_t(rows) * size_t(cols >> 1));
        std::vector<char> a(size_t(rows) * size_t(cols >> 5));
        split_mxfp4_blocks(raw.data(), rows, cols, w.data(), a.data());
        const void * p = up(w.data(), w.size());
        const void * aux = up(a.data(), a.size());
        return {p, GGML_MXFP4, rows, cols, aux, this};
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        tqllm_cuda::mxfp4_matvec(m.p, m.aux, x, y, false, m.rows, m.cols, n, s, 0);
    }
    bool has_matvec_ld() const override { return true; }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        if (ldy < m.rows) return false;
        tqllm_cuda::mxfp4_matvec(m.p, m.aux, x, y, false, m.rows, m.cols, n, s, ldy);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        tqllm_cuda::mxfp4_matvec(m.p, m.aux, x, y, true, m.rows, m.cols, n, s, 0);
    }
    int max_exact_cols() const override { return 8; }
    int max_batch_cols() const override { return 8; }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        tqllm_cuda::mxfp4_dequant_h(m.p, m.aux, out, m.rows, m.cols, s);
    }
    bool has_expert_matvec() const override { return true; }
    bool has_expert_matvec2() const override { return true; }
    bool has_expert_dedup() const override { return true; }
    bool has_expert_gemm() const override { return true; }
    static void check_expert_bank(const char * op, const Mat & m, int rows, int experts, int capacity) {
        if (experts > 0 && capacity > 0 && (rows <= 0 || int64_t(experts) * int64_t(rows) > int64_t(m.rows)))
            throw std::invalid_argument(std::string("MXFP4: ") + op + " rows exceed matrix bank");
    }
    bool expert_gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                     const int * counts, const int * groups, int capacity, int experts,
                     int topk, bool per_slot_input, cudaStream_t s) const override {
        check_expert_bank("expert_gemm", m, rows, experts, capacity);
        tqllm_cuda::mxfp4_expert_gemm(m.p, m.aux, x, y, rows, m.cols, counts, groups, capacity, experts, topk,
                                      per_slot_input, s);
        return true;
    }
    bool expert_gemm_with_host_counts(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                                      const int * counts, const int * host_counts, const int * groups,
                                      int capacity, int experts, int topk, bool per_slot_input,
                                      cudaStream_t s) const override {
        check_expert_bank("expert_gemm_with_host_counts", m, rows, experts, capacity);
        tqllm_cuda::mxfp4_expert_gemm_with_host_counts(m.p, m.aux, x, y, rows, m.cols, counts, host_counts, groups,
                                                       capacity, experts, topk, per_slot_input, s);
        return true;
    }
    bool expert_gemm_clamped_relu_sqr_h(const Mat & m, const __half * x, __half * y, int rows, float clamp_scale,
                                        const int * counts, const int * host_counts, const int * groups,
                                        int capacity, int experts, int topk, bool per_slot_input,
                                        cudaStream_t s) const override {
        check_expert_bank("expert_gemm_clamped_relu_sqr_h", m, rows, experts, capacity);
        tqllm_cuda::mxfp4_expert_gemm_clamped_relu_sqr_h(m.p, m.aux, x, y, rows, m.cols, clamp_scale, counts,
                                                         host_counts, groups, capacity, experts, topk,
                                                         per_slot_input, s);
        return true;
    }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                       const int * ids, int n, int topk, bool per_expert_input, cudaStream_t s) const override {
        tqllm_cuda::mxfp4_expert_matvec(m.p, m.aux, x, y, rows, m.cols, ids, n, topk, per_expert_input, s);
    }
    void expert_matvec2(const Mat & a, const Mat & b, const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                        int rows, const int * ids, int n, int topk, cudaStream_t s) const override {
        if (a.cols != b.cols) throw std::runtime_error("MXFP4: paired experts need equal columns");
        tqllm_cuda::mxfp4_expert_matvec2(a.p, a.aux, b.p, b.aux, x, ya, yb, rows, a.cols, ids, n, topk, s);
    }
    void expert_matvec_dedup(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                             const int * dmap, int groups, cudaStream_t s) const override {
        tqllm_cuda::mxfp4_expert_matvec_dedup(m.p, m.aux, x, y, rows, m.cols, dmap, groups, s);
    }
    void expert_matvec_dedup2(const Mat & a, const Mat & b, const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                              int rows, const int * dmap, int groups, cudaStream_t s) const override {
        if (a.cols != b.cols) throw std::runtime_error("MXFP4: paired dedup experts need equal columns");
        tqllm_cuda::mxfp4_expert_matvec_dedup2(a.p, a.aux, b.p, b.aux, x, ya, yb, rows, a.cols, dmap, groups, s);
    }
};

}  // namespace

void register_mxfp4() { register_weight_format(GGML_MXFP4, std::make_unique<Mxfp4>()); }

}  // namespace tqllm::formats
