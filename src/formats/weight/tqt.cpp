#include "quant_kernels.cuh"
#include "weight_format.hpp"
#include "gguf.hpp"
#include "fnt.cuh"

#include <cstring>
#include <stdexcept>
#include <string>

namespace tqllm_cuda {
void tqt3_matvec_bf16(const uint8_t * w, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k, int ncols,
                        int ldy, cudaStream_t s);
void tqt3_matvec(const uint8_t * w, const __half * sc, const __half * xh, float * y, int rows, int k, int ncols, cudaStream_t s);
void tqt3_dequant_h(const uint8_t * w, const __half * sc, __half * out, int rows, int k, cudaStream_t s);
void tqt3_gemm_h(const uint8_t * w, const __half * sc, const __half * xh, __nv_bfloat16 * y, int rows, int k, int n, int ldy,
                   cudaStream_t s);
void tqt3_dequant_i8(const uint8_t * w, const __half * sc, int8_t * out, float * scale, int rows, int k, cudaStream_t s,
                       const float * cm = nullptr);
}  // namespace tqllm_cuda

namespace tqllm::formats {
namespace {
// TQT (docs/reference/formats.md; files: GGUF type 306 + tqllm.tqt.code = "tqt-c2-v1"): TQ4's rotated basis, per 128
// weights an FP16 scale + 64 bytes of a tail-biting bitshift-trellis stream (2 weights per byte step, 18-bit window, the
// table-free code c2, tqt.cu); 66 bytes as TQ4. Split at load into codes [rows][cols / 2] (the file's 64 stream bytes
// unchanged) and scales [rows][cols / 128], the TQ4 layout, so row ranges and the scale handling match TQ4.
// file bytes [rows * cols / 128][2 + KB * 8] -> codes [rows][cols / 128 * KB * 8] + scales [rows][cols / 128]
template <int KB>
Mat load_tqt_kb(const std::vector<char> & raw, int rows, int cols, uint32_t gguf_type, const Upload & up,
                const WeightFormat * fmt) {
    if (cols % 128) throw std::runtime_error("TQT: the row length must be a multiple of 128");
    const size_t sb = size_t(KB) * 8u, gb = 2u + sb;
    const int64_t ng = int64_t(rows) * cols / 128;
    if (raw.size() != size_t(ng) * gb) throw std::runtime_error("TQT: tensor bytes do not match its shape");
    std::vector<uint8_t> codes(size_t(ng) * sb);
    std::vector<__half> sc(static_cast<size_t>(ng));
    for (int64_t g = 0; g < ng; ++g) {
        std::memcpy(&sc[g], raw.data() + g * gb, 2);
        std::memcpy(codes.data() + g * sb, raw.data() + g * gb + 2, sb);
    }
    const void * p = up(codes.data(), codes.size());
    const void * scp = up(sc.data(), sc.size() * sizeof(__half));
    return {p, gguf_type, rows, cols, scp, fmt};
}
Mat load_tqt(const std::vector<char> & raw, int rows, int cols, const Upload & up, const WeightFormat * fmt) {
    return load_tqt_kb<8>(raw, rows, cols, GGML_TQT, up, fmt);
}
// Routed TQT / TQT3 / TQT2 experts (types 306 / 308 / 307): plain basis; the trellis kernels
// (tqt_experts.cu over fnt_kernels.cuh: kb 8 / 6 / 4, one scale per 128) rotate their inputs by TQ4's Hadamard.
template <int KB, uint32_t GGUF_TY>
struct TqtExpertsTmpl final : WeightFormat {
    static constexpr tqllm_cuda::Trellis kCode{KB, 128, false};
    const char * name() const override {
        return KB == 8 ? "TQT-experts" : (KB == 6 ? "TQT3-experts" : "TQT2-experts");
    }
    Basis basis() const override { return Basis::Plain; }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const override {
        return load_tqt_kb<KB>(raw, rows, cols, GGUF_TY, up, this);
    }
    static const __half * s(const Mat & m) { return static_cast<const __half *>(m.aux); }
    size_t row_bytes(int cols) const override { return size_t(cols / 128) * size_t(KB) * 8u; }
    size_t aux_row_bytes(int cols) const override { return size_t(cols / 128) * 2u; }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t st) const override {
        tqllm_cuda::fnt_expert_matvec(kCode, m.p, s(m), x, y, m.rows, m.cols, 1, nullptr, n, 1, true, st);
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t st) const override {
        tqllm_cuda::fnt_matvec_f32(kCode, m.p, s(m), x, y, m.rows, m.cols, n, st);
    }
    bool has_expert_matvec() const override { return true; }
    bool has_expert_matvec2() const override { return true; }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows, const int * ids, int n, int topk,
                       bool per_expert, cudaStream_t st) const override {
        if (rows <= 0 || m.rows % rows) throw std::invalid_argument("TQT experts: invalid stacked experts");
        tqllm_cuda::fnt_expert_matvec(kCode, m.p, s(m), x, y, rows, m.cols, m.rows / rows, ids, n, topk, per_expert, st);
    }
    void expert_matvec2(const Mat & a, const Mat & b, const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, const int * ids,
                        int n, int topk, cudaStream_t st) const override {
        if (rows <= 0 || a.rows % rows || b.rows != a.rows || b.cols != a.cols) throw std::invalid_argument("TQT experts: invalid paired stacked experts");
        tqllm_cuda::fnt_expert_matvec2(kCode, a.p, s(a), b.p, s(b), x, ya, yb, rows, a.cols, a.rows / rows, ids, n, topk, st);
    }
    bool expert_gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows, const int * counts, const int * groups,
                     int capacity, int experts, int topk, bool per_expert, cudaStream_t st) const override {
        tqllm_cuda::fnt_expert_grouped(kCode, m.p, s(m), x, y, rows, m.cols, counts, groups, capacity, experts, topk, per_expert, st);
        return true;
    }
    bool has_expert_gemm_rot() const override { return true; }
    void rot128_rows(const __half * x, __half * xr, int rows, int cols, cudaStream_t st) const override {
        tqllm_cuda::fnt_rot128_rows(x, xr, rows, cols, st);
    }
    void swiglu_bf16_h_rot128(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * xr, int rows, int cols, cudaStream_t st) const override {
        tqllm_cuda::fnt_swiglu_bf16_h_rot128(g, u, xr, rows, cols, st);
    }
    bool expert_gemm_rot(const Mat & m, const __half * xr, __nv_bfloat16 * y, int rows, const int * counts, const int * groups,
                         int capacity, int experts, int topk, bool per_expert, cudaStream_t st) const override {
        tqllm_cuda::fnt_expert_grouped_rot(kCode, m.p, s(m), xr, y, rows, m.cols, counts, groups, capacity, experts, topk, per_expert, st);
        return true;
    }
    bool expert_gemm_gateup_rot(const Mat & g, const Mat & u, const __half * xr, __half * y, int rows, const int * counts, const int * groups,
                                int capacity, int experts, int topk, cudaStream_t st) const override {
        if (!tqllm::has_mma_m16n8() || g.fmt != u.fmt || g.cols != u.cols || g.rows != u.rows) return false;
        tqllm_cuda::fnt_expert_grouped_gateup_rot(kCode, g.p, s(g), u.p, s(u), xr, y, rows, g.cols, counts, groups, capacity, experts, topk, st);
        return true;
    }
    bool has_expert_matvec_rot() const override { return tqllm::has_mma_m16n8(); }
    void expert_matvec_rot(const Mat & m, const __half * xr, __nv_bfloat16 * y, int rows, const int * ids, int n, int topk,
                           bool per_expert, cudaStream_t st) const override {
        if (rows <= 0 || m.rows % rows) throw std::invalid_argument("TQT experts: invalid stacked experts");
        tqllm_cuda::fnt_expert_matvec_rot(kCode, m.p, s(m), xr, y, rows, m.cols, m.rows / rows, ids, n, topk, per_expert, st);
    }
    void expert_matvec2_rot(const Mat & a, const Mat & b, const __half * xr, __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, const int * ids,
                            int n, int topk, cudaStream_t st) const override {
        if (rows <= 0 || a.rows % rows || b.rows != a.rows || b.cols != a.cols) throw std::invalid_argument("TQT experts: invalid paired stacked experts");
        tqllm_cuda::fnt_expert_matvec2_rot(kCode, a.p, s(a), b.p, s(b), xr, ya, yb, rows, a.cols, a.rows / rows, ids, n, topk, st);
    }
    void expert_matvec_dedup_rot(const Mat & m, const __half * xr, __nv_bfloat16 * y, int rows, const int * dmap, int groups,
                                 cudaStream_t st) const override {
        tqllm_cuda::fnt_expert_dedup_rot(kCode, m.p, s(m), xr, y, rows, m.cols, dmap, groups, st);
    }
    void expert_matvec_dedup2_rot(const Mat & a, const Mat & b, const __half * xr, __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows,
                                  const int * dmap, int groups, cudaStream_t st) const override {
        if (a.cols != b.cols) throw std::invalid_argument("TQT experts: paired pre-rotated dedup column mismatch");
        tqllm_cuda::fnt_expert_dedup2_rot(kCode, a.p, s(a), b.p, s(b), xr, ya, yb, rows, a.cols, dmap, groups, st);
    }
    bool has_expert_dedup() const override { return true; }
    void expert_matvec_dedup(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows, const int * dmap, int groups,
                             cudaStream_t st) const override {
        tqllm_cuda::fnt_expert_dedup(kCode, m.p, s(m), x, y, rows, m.cols, dmap, groups, st);
    }
    void expert_matvec_dedup2(const Mat & a, const Mat & b, const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows,
                              const int * dmap, int groups, cudaStream_t st) const override {
        if (a.cols != b.cols) throw std::invalid_argument("TQT experts: paired dedup column mismatch");
        tqllm_cuda::fnt_expert_dedup2(kCode, a.p, s(a), b.p, s(b), x, ya, yb, rows, a.cols, dmap, groups, st);
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t st) const override {
        tqllm_cuda::fnt_dequant_h(kCode, m.p, s(m), out, m.rows, m.cols, st);
    }
};
using TqtExperts = TqtExpertsTmpl<8, GGML_TQT>;
using Tqt3Experts = TqtExpertsTmpl<6, GGML_TQT3>;
using Tqt2Experts = TqtExpertsTmpl<4, GGML_TQT2>;

struct Tqt final : WeightFormat {
    const char * name() const override { return "TQT"; }
    Basis basis() const override { return Basis::Tq4Rot128; }
    int max_matvec_cols() const override { return 16; }  // single-request tree verify up to 16 nodes (as TQ4)
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const override {
        return load_tqt(raw, rows, cols, up, this);
    }
    const WeightFormat * expert_format() const override { static const TqtExperts e; return &e; }
    static const uint8_t * w(const Mat & m) { return static_cast<const uint8_t *>(m.p); }
    static const __half * s(const Mat & m) { return static_cast<const __half *>(m.aux); }
    bool has_matvec_ld() const override { return true; }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t st) const override {
        tqllm_cuda::tqt_matvec_bf16(w(m), s(m), x, y, m.rows, m.cols, n, ldy, st);
        return true;
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t st) const override {
        tqllm_cuda::tqt_matvec_bf16(w(m), s(m), x, y, m.rows, m.cols, n, m.rows, st);
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t st) const override {
        tqllm_cuda::tqt_matvec(w(m), s(m), x, y, m.rows, m.cols, n, st);
    }
    size_t row_bytes(int cols) const override { return size_t(cols) / 2; }
    size_t aux_row_bytes(int cols) const override { return size_t(cols) / 128 * 2; }
    void dequant_h(const Mat & m, __half * out, cudaStream_t st) const override {
        tqllm_cuda::tqt_dequant_h(w(m), s(m), out, m.rows, m.cols, st);
    }
    bool dequant_rows_h(const Mat & m, __half * out, int row0, int nrows, cudaStream_t st) const override {
        tqllm_cuda::tqt_dequant_h(w(m) + size_t(row0) * row_bytes(m.cols), s(m) + size_t(row0) * (m.cols / 128), out, nrows,
                                    m.cols, st);
        return true;
    }
    // native prefill GEMM (as TQ4): chunks below the cuBLAS crossover and the FP16 path without an FP16 weight copy
    bool has_gemm() const override { return tqllm::has_mma_m16n8(); }
    bool gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t st) const override {
        tqllm_cuda::tqt_gemm_h(w(m), s(m), x, y, m.rows, m.cols, n, m.rows, st);
        return true;
    }
    bool has_dequant_i8() const override { return true; }
    bool dequant_i8(const Mat & m, int8_t * w8, float * row_scale, cudaStream_t st) const override {
        tqllm_cuda::tqt_dequant_i8(w(m), s(m), w8, row_scale, m.rows, m.cols, st);
        return true;
    }
    bool has_dequant_i8_cm() const override { return true; }
    bool dequant_i8_cm(const Mat & m, const float * cm, int8_t * w8, float * row_scale, cudaStream_t st) const override {
        tqllm_cuda::tqt_dequant_i8(w(m), s(m), w8, row_scale, m.rows, m.cols, st, cm);
        return true;
    }
};

// Dense TQT3 (GGUF 308 + tqllm.tqt3.code = "tqt3-c1-v1"): TQ4's rotated basis for dense models; routed experts
// use expert_format() -> Tqt3Experts (Basis::Plain) so MoE engines stay unchanged.
struct Tqt3 final : WeightFormat {
    const char * name() const override { return "TQT3"; }
    Basis basis() const override { return Basis::Tq4Rot128; }
    int max_matvec_cols() const override { return 16; }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const override {
        return load_tqt_kb<6>(raw, rows, cols, GGML_TQT3, up, this);
    }
    const WeightFormat * expert_format() const override { static const Tqt3Experts e; return &e; }
    static const uint8_t * w(const Mat & m) { return static_cast<const uint8_t *>(m.p); }
    static const __half * s(const Mat & m) { return static_cast<const __half *>(m.aux); }
    bool has_matvec_ld() const override { return true; }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t st) const override {
        tqllm_cuda::tqt3_matvec_bf16(w(m), s(m), x, y, m.rows, m.cols, n, ldy, st);
        return true;
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t st) const override {
        tqllm_cuda::tqt3_matvec_bf16(w(m), s(m), x, y, m.rows, m.cols, n, m.rows, st);
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t st) const override {
        tqllm_cuda::tqt3_matvec(w(m), s(m), x, y, m.rows, m.cols, n, st);
    }
    size_t row_bytes(int cols) const override { return size_t(cols / 128) * 48u; }
    size_t aux_row_bytes(int cols) const override { return size_t(cols / 128) * 2u; }
    void dequant_h(const Mat & m, __half * out, cudaStream_t st) const override {
        tqllm_cuda::tqt3_dequant_h(w(m), s(m), out, m.rows, m.cols, st);
    }
    bool dequant_rows_h(const Mat & m, __half * out, int row0, int nrows, cudaStream_t st) const override {
        tqllm_cuda::tqt3_dequant_h(w(m) + size_t(row0) * row_bytes(m.cols),
                                   s(m) + size_t(row0) * size_t(m.cols / 128),
                                   out, nrows, m.cols, st);
        return true;
    }
    bool has_gemm() const override { return tqllm::has_mma_m16n8(); }
    bool gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t st) const override {
        tqllm_cuda::tqt3_gemm_h(w(m), s(m), x, y, m.rows, m.cols, n, m.rows, st);
        return true;
    }
    bool has_dequant_i8() const override { return true; }
    bool dequant_i8(const Mat & m, int8_t * w8, float * row_scale, cudaStream_t st) const override {
        tqllm_cuda::tqt3_dequant_i8(w(m), s(m), w8, row_scale, m.rows, m.cols, st);
        return true;
    }
    bool has_dequant_i8_cm() const override { return true; }
    bool dequant_i8_cm(const Mat & m, const float * cm, int8_t * w8, float * row_scale, cudaStream_t st) const override {
        tqllm_cuda::tqt3_dequant_i8(w(m), s(m), w8, row_scale, m.rows, m.cols, st, cm);
        return true;
    }
};
}  // namespace
void register_tqt() {
    register_weight_format(GGML_TQT, std::make_unique<Tqt>());
    register_weight_format(GGML_TQT3, std::make_unique<Tqt3>());
    register_weight_format(GGML_TQT2, std::make_unique<Tqt2Experts>());
}
}  // namespace tqllm::formats
