#include "dev_alloc.cuh"
#include "gguf.hpp"
#include "quant_kernels.cuh"
#include "weight_format.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace tqllm::formats {
namespace {
// Dense GGUF matrices: BF16 (30) and F16 (1) run as stored; F32 (0) is stored as BF16 (round to nearest even), as the
// 27B loader does. Prefill uses dequant_h + cuBLAS (no fused gemm).
struct Fp final : WeightFormat {
    bool bf16; uint32_t id;
    Fp(bool b, uint32_t i) : bf16(b), id(i) {}
    const char * name() const override { return id == 0 ? "F32" : bf16 ? "BF16" : "F16"; }
    Basis basis() const override { return Basis::Plain; }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const override {
        const size_t n = size_t(rows) * cols;
        if (id != 0) return {up(raw.data(), n * 2), id, rows, cols, nullptr, this};
        std::vector<uint16_t> b(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u; std::memcpy(&u, raw.data() + 4 * i, 4);
            b[i] = uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
        }
        return {up(b.data(), n * 2), 30, rows, cols, nullptr, this};
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        tqllm_cuda::fp_matvec(bf16, m.p, x, y, false, m.rows, m.cols, n, s);
    }
    bool has_matvec_ld() const override { return true; }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_cuda::fp_matvec(bf16, m.p, x, y, false, m.rows, m.cols, n, s, ldy);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        tqllm_cuda::fp_matvec(bf16, m.p, x, y, true, m.rows, m.cols, n, s);
    }
    // The kernel answers 1..16 columns and a column's bits do not depend on the batch width, so both verify and batched
    // verify may run 16 at once. max_matvec_cols() stays at its default 8: engines choose their path by it.
    int max_exact_cols() const override { return 16; }
    int max_batch_cols() const override { return 16; }
    bool has_expert_matvec() const override { return id == GGML_BF16 || id == GGML_F16; }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                       const int * ids, int n, int topk, bool per_expert_input, cudaStream_t s) const override {
        if (!has_expert_matvec())
            throw std::logic_error("Fp::expert_matvec is only supported for BF16 and F16");
        tqllm_cuda::fp_expert_matvec(bf16, m.p, x, y, rows, m.cols, ids, n, topk, per_expert_input, s);
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        tqllm_cuda::fp_dequant_h(bf16, m.p, out, size_t(m.rows) * m.cols, s);
    }
    size_t row_bytes(int cols) const override { return size_t(cols) * 2; }
};
}  // namespace
void register_fp() {
    register_weight_format(30, std::make_unique<Fp>(true, 30));
    register_weight_format(1, std::make_unique<Fp>(false, 1));
    register_weight_format(0, std::make_unique<Fp>(true, 0));
}
}  // namespace tqllm::formats

namespace tqllm {
Mat load_dense_requant(const void * raw_host, uint32_t src_type, int rows, int cols, int dst_fmt,
                       const std::function<void *(size_t)> & alloc_dev, cudaStream_t s) {
    if (!raw_host || rows <= 0 || cols <= 0 || (cols % 32) != 0)
        throw std::invalid_argument("load_dense_requant: invalid matrix geometry");
    if (src_type != GGML_BF16 && src_type != GGML_F16)
        throw std::invalid_argument("load_dense_requant: expected BF16 or F16 source");
    if (dst_fmt != 0 && dst_fmt != 1 && dst_fmt != 2)
        throw std::invalid_argument("load_dense_requant: dst_fmt must be 0 (Q8E), 1 (MXFP8), or 2 (NVF4)");
    if ((dst_fmt == 0 || dst_fmt == 2) && (cols % 64) != 0)
        throw std::invalid_argument("load_dense_requant: Q8E and NVF4 require cols % 64 == 0");

    const size_t dst_w_row_b = (dst_fmt == 0) ? size_t(cols)
                             : (dst_fmt == 1) ? size_t(cols + cols / 32)
                                              : size_t(cols / 2);
    const size_t aux_row_b = (dst_fmt == 0) ? size_t(cols / 32) * sizeof(__half)
                           : (dst_fmt == 2) ? (size_t(cols / 16) + 4u)
                                            : 0u;
    const size_t w_bytes = size_t(rows) * dst_w_row_b;
    const size_t aux_bytes = size_t(rows) * aux_row_b;
    auto * dst_w = static_cast<uint8_t *>(alloc_dev(w_bytes));
    void * dst_aux = aux_bytes ? alloc_dev(aux_bytes) : nullptr;

    const size_t src_row_b = size_t(cols) * sizeof(uint16_t);
    const int slab_rows = std::max(1, std::min(rows, int((size_t(32) << 20) / src_row_b)));
    void * stage_dev = nullptr;
    struct StageGuard {
        void ** p;
        ~StageGuard() noexcept { if (*p) (void)tqllm_cuda::dev_free(*p); }
    } guard{&stage_dev};
    if (const cudaError_t e = tqllm_cuda::dev_malloc(&stage_dev, size_t(slab_rows) * src_row_b); e != cudaSuccess)
        throw std::runtime_error(std::string("load_dense_requant: staging malloc failed: ") + cudaGetErrorString(e));

    const auto * src_bytes = static_cast<const char *>(raw_host);
    const bool src_bf16 = (src_type == GGML_BF16);
    for (int r0 = 0; r0 < rows; r0 += slab_rows) {
        const int nr = std::min(slab_rows, rows - r0);
        const cudaError_t ec = cudaMemcpyAsync(stage_dev, src_bytes + size_t(r0) * src_row_b,
                                               size_t(nr) * src_row_b, cudaMemcpyHostToDevice, s);
        if (ec != cudaSuccess)
            throw std::runtime_error(std::string("load_dense_requant: staging copy failed: ") + cudaGetErrorString(ec));
        void * aux_dst = dst_aux ? (static_cast<uint8_t *>(dst_aux) + size_t(r0) * aux_row_b) : nullptr;
        tqllm_cuda::dense_requant_from_fp(src_bf16, dst_fmt, stage_dev,
                                          dst_w + size_t(r0) * dst_w_row_b, aux_dst, nr, cols, s);
    }
    if (const cudaError_t es = cudaStreamSynchronize(s); es != cudaSuccess)
        throw std::runtime_error(std::string("load_dense_requant: stream sync failed: ") + cudaGetErrorString(es));

    if (dst_fmt == 0) {
        tqllm_cuda::u4h_family_tune(18, dst_w, dst_aux, rows, cols, s);
        return {dst_w, 1020u, rows, cols, dst_aux, weight_format(1020u)};
    }
    if (dst_fmt == 2) {
        tqllm_cuda::u4h_family_tune(16, dst_w, dst_aux, rows, cols, s);
        return {dst_w, 1018u, rows, cols, dst_aux, weight_format(1018u)};
    }
    return {dst_w, GGML_MXFP8, rows, cols, nullptr, weight_format(GGML_MXFP8)};
}
}  // namespace tqllm
