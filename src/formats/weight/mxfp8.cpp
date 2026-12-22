#include "quant_kernels.cuh"
#include "weight_format.hpp"
#include "gguf.hpp"

#include <stdexcept>

namespace tqllm::formats {
namespace {
// MXFP8 (GGML_MXFP8): rows of cols E4M3 then the row's cols / 32 E8M0 scales (cols % 32); run as stored, dense prefill
// through dequant_h, routed experts through expert_matvec / expert_gemm.
struct Mxfp8 final : WeightFormat {
    const char * name() const override { return "MXFP8"; }
    Basis basis() const override { return Basis::Plain; }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const override {
        if (cols % 32 || raw.size() != size_t(rows) * cols + size_t(rows) * (cols / 32))
            throw std::runtime_error("MXFP8: expected rows of cols E4M3 + cols/32 scales, cols % 32 == 0");
        return {up(raw.data(), raw.size()), GGML_MXFP8, rows, cols, nullptr, this};
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        tqllm_cuda::mxfp8_matvec(m.p, x, y, false, m.rows, m.cols, n, s, 0);
    }
    bool has_matvec_ld() const override { return true; }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::mxfp8_matvec(m.p, x, y, false, m.rows, m.cols, n, s, ldy);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        tqllm_cuda::mxfp8_matvec(m.p, x, y, true, m.rows, m.cols, n, s, 0);
    }
    // The kernel answers 1..16 columns and a column's bits do not depend on the batch width, so both verify and batched
    // verify may run 16 at once. max_matvec_cols() stays at its default 8: engines choose their path by it.
    int max_exact_cols() const override { return 16; }
    int max_batch_cols() const override { return 16; }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override { tqllm_cuda::mxfp8_dequant_h(m.p, out, m.rows, m.cols, s); }
    int dequant_rows_h_align() const override { return 1; }
    bool dequant_rows_h(const Mat & m, __half * out, int row0, int nrows, cudaStream_t s) const override {
        if (!m.p || !out || row0 < 0 || nrows < 0 || row0 + nrows > m.rows || (m.cols % 32) != 0) return false;
        if (nrows == 0) return true;
        const auto * src = static_cast<const uint8_t *>(m.p) + size_t(row0) * row_bytes(m.cols);
        tqllm_cuda::mxfp8_dequant_h(src, out, nrows, m.cols, s);
        return true;
    }
    size_t row_bytes(int cols) const override { return size_t(cols) + size_t(cols) / 32; }
    // routed experts on a stacked bank (MixedExpertCache slots or the whole stack): any cols % 32
    bool has_expert_matvec() const override { return true; }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows, const int * ids, int n, int topk, bool per_expert_input,
                       cudaStream_t s) const override {
        tqllm_cuda::mxfp8_expert_matvec(m.p, x, y, rows, m.cols, ids, n, topk, per_expert_input, s);
    }
    bool expert_gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows, const int * counts, const int * groups, int capacity, int experts,
                     int topk, bool per_expert_input, cudaStream_t s) const override {
        tqllm_cuda::mxfp8_expert_gemm(m.p, x, y, rows, m.cols, counts, groups, capacity, experts, topk, per_expert_input, s);
        return true;
    }
};
}  // namespace
void register_mxfp8() { register_weight_format(GGML_MXFP8, std::make_unique<Mxfp8>()); }
}  // namespace tqllm::formats
