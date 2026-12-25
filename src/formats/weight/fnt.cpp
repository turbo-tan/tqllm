#include "device_caps.hpp"
#include "weight_format.hpp"
#include "gguf.hpp"
#include "fnt.cuh"
#include "fnt_slots.hpp"

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm::formats {
namespace {
// FNT-k / FNT-kX (docs/reference/formats.md "FNT"; GGUF types 330-333 / 338-341 + tqllm.fnt.code = "fnt-c2w16-v1"): per 640 weights an FP16
// scale + 5 tail-biting trellis streams of k * 8 bytes (128 weights each); types 334-337 (k = 8: 342): per 512 weights a scale + 4 streams.
// k = 2 / 3: types 343 / 344 (512 weights) and 345 / 346 (640). Types 380-383 (k = 2 .. 5): per 768 weights a scale + 6 streams.
// Split at load into streams [rows][cols / 128][k * 8 B] and scales [rows][cols / group], so a row range is a matrix of its
// own (expert slots: row_bytes / aux_row_bytes).
// Plain basis for the engine: the kernels rotate their inputs (fnt.cu).
// The expert kernels of one trellis matrix format; `code` names the streams of a launch's matrices (b: up of a pair).
struct FntExperts : WeightFormat {
    Basis basis() const override { return Basis::Plain; }
    virtual tqllm_cuda::Trellis code(const Mat & a, const Mat & b) const = 0;
    virtual bool mix() const { return false; }
    static const __half * s(const Mat & m) { return static_cast<const __half *>(m.aux); }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t st) const override {
        tqllm_cuda::fnt_expert_matvec(code(m, m), m.p, s(m), x, y, m.rows, m.cols, 1, nullptr, n, 1, true, st);
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t st) const override {
        tqllm_cuda::fnt_matvec_f32(code(m, m), m.p, s(m), x, y, m.rows, m.cols, n, st);
    }
    bool has_expert_matvec() const override { return true; }
    bool has_expert_matvec2() const override { return true; }
    bool has_expert_matvec2_swiglu() const override { return !tqllm::has_mma_m16n8(); }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows, const int * ids, int n, int topk,
                       bool per_expert, cudaStream_t st) const override {
        if (rows <= 0 || m.rows % rows) throw std::invalid_argument(std::string(name()) + ": invalid stacked experts");
        tqllm_cuda::fnt_expert_matvec(code(m, m), m.p, s(m), x, y, rows, m.cols, m.rows / rows, ids, n, topk, per_expert, st);
    }
    void expert_matvec2(const Mat & a, const Mat & b, const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, const int * ids,
                        int n, int topk, cudaStream_t st) const override {
        if (rows <= 0 || a.rows % rows || b.rows != a.rows || b.cols != a.cols) throw std::invalid_argument(std::string(name()) + ": invalid paired stacked experts");
        tqllm_cuda::fnt_expert_matvec2(code(a, b), a.p, s(a), b.p, s(b), x, ya, yb, rows, a.cols, a.rows / rows, ids, n, topk, st);
    }
    void expert_matvec2_swiglu(const Mat & a, const Mat & b, const __half * x, __half * yh, int rows, const int * ids,
                               int n, int topk, cudaStream_t st) const override {
        if (rows <= 0 || a.rows % rows || b.rows != a.rows || b.cols != a.cols) throw std::invalid_argument(std::string(name()) + ": invalid paired swiglu experts");
        tqllm_cuda::fnt_expert_matvec2_swiglu(code(a, b), a.p, s(a), b.p, s(b), x, yh, rows, a.cols, a.rows / rows, ids, n, topk, st);
    }
    bool expert_gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows, const int * counts, const int * groups,
                     int capacity, int experts, int topk, bool per_expert, cudaStream_t st) const override {
        tqllm_cuda::fnt_expert_grouped(code(m, m), m.p, s(m), x, y, rows, m.cols, counts, groups, capacity, experts, topk, per_expert, st);
        return true;
    }
    bool has_expert_gemm_rot() const override { return !mix(); }
    void rot128_rows(const __half * x, __half * xr, int rows, int cols, cudaStream_t st) const override {
        tqllm_cuda::fnt_rot128_rows(x, xr, rows, cols, st);
    }
    void swiglu_bf16_h_rot128(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * xr, int rows, int cols, cudaStream_t st) const override {
        tqllm_cuda::fnt_swiglu_bf16_h_rot128(g, u, xr, rows, cols, st);
    }
    bool expert_gemm_rot(const Mat & m, const __half * xr, __nv_bfloat16 * y, int rows, const int * counts, const int * groups,
                         int capacity, int experts, int topk, bool per_expert, cudaStream_t st) const override {
        if (mix()) return false;
        tqllm_cuda::fnt_expert_grouped_rot(code(m, m), m.p, s(m), xr, y, rows, m.cols, counts, groups, capacity, experts, topk, per_expert, st);
        return true;
    }
    bool expert_gemm_gateup_rot(const Mat & g, const Mat & u, const __half * xr, __half * y, int rows, const int * counts, const int * groups,
                                int capacity, int experts, int topk, cudaStream_t st) const override {
        if (mix() || !tqllm::has_mma_m16n8() || g.fmt != u.fmt || g.cols != u.cols || g.rows != u.rows) return false;
        tqllm_cuda::fnt_expert_grouped_gateup_rot(code(g, u), g.p, s(g), u.p, s(u), xr, y, rows, g.cols, counts, groups, capacity, experts, topk, st);
        return true;
    }
    bool has_expert_matvec_rot() const override { return !mix() && tqllm::has_mma_m16n8(); }
    void expert_matvec_rot(const Mat & m, const __half * xr, __nv_bfloat16 * y, int rows, const int * ids, int n, int topk,
                           bool per_expert, cudaStream_t st) const override {
        if (rows <= 0 || m.rows % rows) throw std::invalid_argument(std::string(name()) + ": invalid stacked experts");
        tqllm_cuda::fnt_expert_matvec_rot(code(m, m), m.p, s(m), xr, y, rows, m.cols, m.rows / rows, ids, n, topk, per_expert, st);
    }
    void expert_matvec2_rot(const Mat & a, const Mat & b, const __half * xr, __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, const int * ids,
                            int n, int topk, cudaStream_t st) const override {
        if (rows <= 0 || a.rows % rows || b.rows != a.rows || b.cols != a.cols) throw std::invalid_argument(std::string(name()) + ": invalid paired stacked experts");
        tqllm_cuda::fnt_expert_matvec2_rot(code(a, b), a.p, s(a), b.p, s(b), xr, ya, yb, rows, a.cols, a.rows / rows, ids, n, topk, st);
    }
    void expert_matvec_dedup_rot(const Mat & m, const __half * xr, __nv_bfloat16 * y, int rows, const int * dmap, int groups,
                                 cudaStream_t st) const override {
        tqllm_cuda::fnt_expert_dedup_rot(code(m, m), m.p, s(m), xr, y, rows, m.cols, dmap, groups, st);
    }
    void expert_matvec_dedup2_rot(const Mat & a, const Mat & b, const __half * xr, __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows,
                                  const int * dmap, int groups, cudaStream_t st) const override {
        if (a.cols != b.cols) throw std::invalid_argument(std::string(name()) + ": paired pre-rotated dedup column mismatch");
        tqllm_cuda::fnt_expert_dedup2_rot(code(a, b), a.p, s(a), b.p, s(b), xr, ya, yb, rows, a.cols, dmap, groups, st);
    }
    bool has_expert_dedup() const override { return true; }
    void expert_matvec_dedup(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows, const int * dmap, int groups,
                             cudaStream_t st) const override {
        tqllm_cuda::fnt_expert_dedup(code(m, m), m.p, s(m), x, y, rows, m.cols, dmap, groups, st);
    }
    void expert_matvec_dedup2(const Mat & a, const Mat & b, const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows,
                              const int * dmap, int groups, cudaStream_t st) const override {
        if (a.cols != b.cols) throw std::invalid_argument(std::string(name()) + ": paired dedup column mismatch");
        tqllm_cuda::fnt_expert_dedup2(code(a, b), a.p, s(a), b.p, s(b), x, ya, yb, rows, a.cols, dmap, groups, st);
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t st) const override {
        tqllm_cuda::fnt_dequant_h(code(m, m), m.p, s(m), out, m.rows, m.cols, st);
    }
};
struct Fnt final : FntExperts {
    explicit Fnt(uint32_t type)
        : type_(type), kb_(gguf_fnt_kb(type)), mix_(gguf_fnt_mix(type)), group_(gguf_fnt_group(type)),
          name_("FNT" + std::to_string(gguf_fnt_kb(type)) + (mix_ ? "X" : "") + (group_ == 640 ? "" : "/" + std::to_string(group_))) {}
    const char * name() const override { return name_.c_str(); }
    size_t row_bytes(int cols) const override { return size_t(cols / 128) * 8 * kb_; }
    size_t aux_row_bytes(int cols) const override { return size_t(cols / group_) * 2; }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const override {
        const size_t sb = size_t(group_ / 128) * 8 * kb_, gb = 2 + sb;
        if (rows <= 0 || cols <= 0 || cols % group_ || raw.size() != size_t(rows) * (cols / group_) * gb)
            throw std::invalid_argument(name_ + ": invalid matrix shape or byte count");
        const size_t ng = size_t(rows) * (cols / group_);
        std::vector<char> streams(ng * sb);
        std::vector<char> sc(ng * 2);
        for (size_t g = 0; g < ng; ++g) {
            std::memcpy(sc.data() + 2 * g, raw.data() + g * gb, 2);
            std::memcpy(streams.data() + g * sb, raw.data() + g * gb + 2, sb);
        }
        const void * p = up(streams.data(), streams.size());
        const void * a = up(sc.data(), sc.size());
        return {p, type_, rows, cols, a, this};
    }
    bool mix() const override { return mix_; }
    tqllm_cuda::Trellis code(const Mat &, const Mat &) const override { return {kb_, group_, mix_}; }
  private:
    uint32_t type_;
    int kb_;
    bool mix_;
    int group_;
    std::string name_;
};
// Expert slots that carry their own rate (fnt_slots.hpp): the experts of a layer stored at different rates in one bank.
// The payload is the slot itself; Mat::layout is the bank's slot size, Mat::meta the device offsets of slots of their own size.
struct FntSlots final : FntExperts {
    explicit FntSlots(int group) : group_(group), type_(group == 768 ? GGML_FNT_SLOTS768 : GGML_FNT_SLOTS) {}
    const char * name() const override { return group_ == 768 ? "FNT/768 slots" : "FNT slots"; }
    tqllm_cuda::Trellis code(const Mat & a, const Mat & b) const override {
        if (!a.meta != !b.meta || (!a.meta && a.layout != b.layout)) throw std::invalid_argument("FNT slots: gate and up banks differ in layout");
        tqllm_cuda::Trellis t{0, group_, false};
        t.stride = a.layout; t.at = static_cast<const uint64_t *>(a.meta); t.at_b = static_cast<const uint64_t *>(b.meta);
        return t;
    }
    bool expert_slot_layout(uint32_t type, int rows, int cols, size_t bytes, size_t & slot) const override {
        if (type != type_ || rows <= 0 || cols <= 0 || cols % group_ || bytes % 16 || bytes > UINT32_MAX || bytes < fnt_slot_bytes(rows, cols, 2, group_)) return false;
        slot = bytes;
        return true;
    }
    void validate_expert_slot(const char * slot, size_t bytes, int rows, int cols) const override { (void) fnt_slot_header(slot, bytes, rows, cols, group_); }
    bool expert_layout_supported(uint8_t k) const override { return k >= 2 && k <= fnt_slot_max_k(group_); }
    size_t expert_layout_bytes(int rows, int cols, uint8_t k) const override { return expert_layout_supported(k) ? fnt_slot_bytes(rows, cols, k, group_) : 0; }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const override {
        (void) fnt_slot_header(raw.data(), raw.size(), rows, cols, group_);
        const void * p = up(raw.data(), raw.size());
        return {p, type_, rows, cols, nullptr, this, nullptr, uint32_t(raw.size())};
    }
    bool has_load_into() const override { return true; }
    bool load_into(const char * raw, size_t raw_bytes, int rows, int cols, void * dst, size_t dst_bytes, void *, size_t aux_bytes, Mat & out) const override {
        if (!raw || !dst || aux_bytes || dst_bytes < raw_bytes) return false;
        (void) fnt_slot_header(raw, raw_bytes, rows, cols, group_);
        std::memcpy(dst, raw, raw_bytes);
        out = {dst, type_, rows, cols, nullptr, this, nullptr, uint32_t(dst_bytes)};
        return true;
    }
  private:
    int group_;
    uint32_t type_;
};
}  // namespace
void register_fnt() {
    for (uint32_t t = GGML_FNT4; t <= GGML_FNT7; ++t) register_weight_format(t, std::make_unique<Fnt>(t));
    for (uint32_t t = GGML_FNT4X; t <= GGML_FNT7X; ++t) register_weight_format(t, std::make_unique<Fnt>(t));
    for (uint32_t t = GGML_FNT4G512; t <= GGML_FNT7G512; ++t) register_weight_format(t, std::make_unique<Fnt>(t));
    for (uint32_t t = GGML_FNT8G512; t <= GGML_FNT3; ++t) register_weight_format(t, std::make_unique<Fnt>(t));  // FNT8/512, FNT2 and FNT3
    for (uint32_t t = GGML_FNT2G768; t <= GGML_FNT5G768; ++t) register_weight_format(t, std::make_unique<Fnt>(t));
    register_weight_format(GGML_FNT_SLOTS, std::make_unique<FntSlots>(512));
    register_weight_format(GGML_FNT_SLOTS768, std::make_unique<FntSlots>(768));
}
}  // namespace tqllm::formats
