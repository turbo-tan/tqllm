#include "fitq2.hpp"
#include "dequant.hpp"
#include "fitq_codec.hpp"
#include "fitq_v2.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>

namespace tqllm {
namespace {

using namespace fitq;

char * align_ptr_v2(char * p, size_t align) {
    const uintptr_t u = reinterpret_cast<uintptr_t>(p);
    return p + ((align - (u & (align - 1u))) & (align - 1u));
}

struct V2TypeSpec {
    uint8_t code;
    const char * name;
    V2Mma mma;
};

V2TypeSpec v2_type_spec(uint32_t type) {
    switch (type) {
        case GGML_FITQ2_PLAIN8: return {kFitqCodePlain8, "FITQ2 PLAIN8", v2_mma_plain8};
        case GGML_FITQ2_FQ0P5:  return {kFitqCodeFq0p5,  "FITQ2 FQ0P5",  v2_mma_fq0p5};
        case GGML_FITQ2_FQ0P75: return {kFitqCodeFq0p75, "FITQ2 FQ0P75", v2_mma_fq0p75};
        case GGML_FITQ2_FQ1:    return {kFitqCodeFq1,    "FITQ2 FQ1",    v2_mma_fq1};
        case GGML_FITQ2_FQ1P25: return {kFitqCodeFq1p25, "FITQ2 FQ1P25", v2_mma_fq1p25};
        case GGML_FITQ2_FQ1P5:  return {kFitqCodeFq1p5,  "FITQ2 FQ1P5",  v2_mma_fq1p5};
        case GGML_FITQ2_FQ1P75: return {kFitqCodeFq1p75, "FITQ2 FQ1P75", v2_mma_fq1p75};
        case GGML_FITQ2_FQ2:    return {kFitqCodeFq2,    "FITQ2 FQ2",    v2_mma_fq2};
        case GGML_FITQ2_FQ2P5:  return {kFitqCodeFq2p5,  "FITQ2 FQ2P5",  v2_mma_fq2p5};
        case GGML_FITQ2_FQ3:    return {kFitqCodeFq3,    "FITQ2 FQ3",    v2_mma_fq3};
        case GGML_FITQ2_FQ3P5:  return {kFitqCodeFq3p5,  "FITQ2 FQ3P5",  v2_mma_fq3p5};
        case GGML_FITQ2_FQ4:    return {kFitqCodeFq4,    "FITQ2 FQ4",    v2_mma_fq4};
        case GGML_FITQ2_FQ4P5:  return {kFitqCodeFq4p5,  "FITQ2 FQ4P5",  v2_mma_fq4p5};
        case GGML_FITQ2_FQ5:    return {kFitqCodeFq5,    "FITQ2 FQ5",    v2_mma_fq5};
        case GGML_FITQ2_FQ5P5:  return {kFitqCodeFq5p5,  "FITQ2 FQ5P5",  v2_mma_fq5p5};
        case GGML_FITQ2_FQ6:    return {kFitqCodeFq6,    "FITQ2 FQ6",    v2_mma_fq6};
        default: throw std::runtime_error("FITQ2: unexpected GGUF type");
    }
}

A8Act checked_v2_act_view(void * buf, int cols, int tokens, const char * prefix) {
    if (!buf || cols <= 0 || (cols % 128) != 0 || tokens <= 0 || (reinterpret_cast<uintptr_t>(buf) & 3u))
        throw std::runtime_error(std::string(prefix) + ": invalid or misaligned A8 activation buffer");
    return make_v2_act_view(buf, cols, tokens);
}

A8Act checked_v2_act_slice(const A8Act & a, int cols, int offset, const char * prefix) {
    if (cols <= 0 || (cols % 128) != 0 || offset < 0 || !v2_act_ptrs_valid(a))
        throw std::runtime_error(std::string(prefix) + ": invalid A8 activation slice");
    return slice_v2_act(a, cols, offset);
}

FitqMat checked_v2_header(const char * data, size_t size, uint32_t type, int rows, int cols) {
    if (!data) throw std::runtime_error("FITQ2: invalid header pointer");
    const bool expert = type == GGML_FITQ2_EXPS;
    const int want_code = expert ? -1 : int(v2_type_spec(type).code);
    return validate_fitq2_header({data, size}, rows, cols, want_code, expert ? 1 : 0, "FITQ2");
}

// FITQ 2.0 streams are already input-major on disk, so load() uploads raw bytes directly with zero CPU transpose.
Mat load_v2_matrix(const WeightFormat & format, uint32_t type, const std::vector<char> & raw,
                   int rows, int cols, const Upload & up) {
    require_v2_s8(format.name());
    const auto hdr = checked_v2_header(raw.data(), raw.size(), type, rows, cols);
    validate_fitq2_f32_scales(raw, hdr, format.name());
    const bool expert = type == GGML_FITQ2_EXPS;
    const auto * device = static_cast<const char *>(up(raw.data(), raw.size()));
    if (!device) throw std::runtime_error(std::string(format.name()) + ": upload returned no device storage");
    if (reinterpret_cast<uintptr_t>(device) & 15u)
        throw std::runtime_error(std::string(format.name()) + ": upload returned unaligned device storage");
    if (expert) return {device, type, rows, cols, nullptr, &format, nullptr, hdr.slot_bytes};
    const size_t scales = sizeof hdr + hdr.sign_bytes;
    const size_t stream = fitq_stream_offset(hdr, false);
    const uint32_t layout = hdr.rot_in_log2 | (uint32_t(hdr.rot_out_log2) << 8);
    return {device + stream, type, rows, cols, device + scales, &format, device, layout};
}

enum class V2DenseActKind : uint8_t {
    F32 = 0,
    F16 = 1,
    F32ClampedReluSqr = 2,
};

struct V2DenseRuntimePlan {
    V2MmaPlan plan;
    bool fused;
    size_t act_b;
    size_t need;
};

V2DenseRuntimePlan plan_v2_dense_runtime(int rows, int cols, int tokens, uint32_t layout,
                                         bool plain8, bool has_shared_act, int groups = 1) noexcept {
    auto plan = plan_v2_dense_mma(rows, cols, tokens, plain8);
    plan.splits = std::clamp(v2_dense_decode_splits(rows, cols, tokens, plain8), 1, plan.splits);
    const bool fused = v2_plan_uses_fused(plan, layout);
    const size_t total_toks = size_t(groups) * size_t(plan.cap);
    const size_t act_b = has_shared_act ? 0 : fitq2_act_buf_bytes(cols, int(total_toks));
    const size_t acc_b = fused ? 0 : fitq_align16(total_toks * size_t(rows) * size_t(plan.splits) * sizeof(float));
    const size_t need = (act_b + acc_b) ? (16u + act_b + acc_b) : 0;
    return {plan, fused, act_b, need};
}

void multiply_v2_dense(const Mat & m, const void * x, V2DenseActKind act_kind, void * y, A8OutMode mode, int n,
                       cudaStream_t s, void * workspace, const A8Act * shared_act, float clamp_scale = 0.0f) {
    if (n <= 0) return;
    if (!m.p || !m.aux || !m.meta || !fitq2_rows_ok(m.rows, m.type == GGML_FITQ2_PLAIN8, (m.layout >> 8) != 0u) ||
        m.cols <= 0 || (m.cols & 127) != 0)
        throw std::invalid_argument("FITQ2: invalid dense matrix shape or pointers");
    const V2TypeSpec spec = v2_type_spec(m.type);
    require_v2_s8(spec.name);
    if (shared_act && !v2_act_ptrs_valid(*shared_act))
        throw std::runtime_error("FITQ2: invalid or misaligned A8 activation pointers");
    if (!shared_act && !x) throw std::runtime_error("FITQ2: null input pointer");
    if (!y) throw std::runtime_error("FITQ2: null output pointer");
    const size_t out_elem = a8_out_elem_bytes(mode);
    auto * y_bytes = static_cast<char *>(y);
    const auto rw = plan_v2_dense_runtime(m.rows, m.cols, n, m.layout, m.type == GGML_FITQ2_PLAIN8, shared_act != nullptr);
    const auto & plan = rw.plan;
    const bool fused = rw.fused;
    Scratch scratch(workspace, rw.need, s);
    char * p = rw.need ? align_ptr_v2(scratch.as<char>(), 16u) : nullptr;
    A8Act local_act{};
    if (!shared_act) {
        local_act = make_v2_act_view(p, m.cols, plan.cap);
        p += rw.act_b;
    }
    auto * accum = fused ? nullptr : reinterpret_cast<float *>(p);

    for (int b = 0; b < n; b += plan.cap) {
        const int count = std::min(plan.cap, n - b);
        A8Act act = shared_act ? slice_v2_act(*shared_act, m.cols, b) : local_act;
        if (!shared_act) {
            const size_t x_off = size_t(b) * size_t(m.cols);
            switch (act_kind) {
                case V2DenseActKind::F32:
                    v2_activate(m, static_cast<const float *>(x) + x_off, count, act, s);
                    break;
                case V2DenseActKind::F32ClampedReluSqr:
                    v2_activate_clamped_relu_sqr(m, static_cast<const float *>(x) + x_off, clamp_scale, count, act, s);
                    break;
                case V2DenseActKind::F16:
                    v2_activate_h(m, static_cast<const __half *>(x) + x_off, count, act, s);
                    break;
            }
        }
        void * y_chunk = y_bytes + size_t(b) * size_t(m.rows) * out_elem;
        spec.mma(m, act, count, plan.tile, plan.splits, accum, y_chunk, mode, s, nullptr);
        if (!fused) v2_epilogue(m, accum, y_chunk, mode, count, plan.splits, s);
    }
    scratch.release();
}

class Fitq2Experts final : public WeightFormat {
public:
    const char * name() const override { return "FITQ2 experts"; }
    Basis basis() const override { return Basis::Plain; }
    bool has_load_into() const override { return true; }
    bool has_expert_matvec() const override { return v2_s8_supported(); }
    bool has_expert_a8() const override { return v2_s8_supported(); }
    bool has_expert_a8_shared_row_map() const override { return v2_s8_supported(); }

    bool expert_layout_supported(uint8_t layout) const override {
        return fitq_is_v2_packed_code(fitq2_layout_code(layout));
    }
    size_t expert_layout_bytes(int rows, int cols, uint8_t layout) const override {
        return fitq2_layout_slot_bytes(rows, cols, layout);
    }
    bool expert_slot_layout(uint32_t type, int rows, int cols, size_t bytes, size_t & slot) const override {
        if (type != GGML_FITQ2_EXPS || rows <= 0 || (rows % 128) != 0 || cols <= 0 || (cols % 128) != 0 ||
            bytes <= sizeof(FitqMat) || (bytes % 64) != 0 || bytes > UINT32_MAX) {
            return false;
        }
        slot = bytes;
        return true;
    }
    void validate_expert_slot(const char * slot, size_t bytes, int rows, int cols) const override {
        size_t eff = bytes;
        if (slot && bytes >= sizeof(FitqMat)) {
            FitqMat peek{};
            std::memcpy(&peek, slot, sizeof peek);
            if (peek.slot_bytes >= sizeof(FitqMat) && peek.slot_bytes <= bytes && (peek.slot_bytes % 64u) == 0u)
                eff = size_t(peek.slot_bytes);
        }
        const auto hdr = checked_v2_header(slot, eff, GGML_FITQ2_EXPS, rows, cols);
        validate_fitq2_f32_scales({slot, eff}, hdr, name());
    }
    void check_expert_support() const override {
        require_v2_s8(name());
    }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const override {
        return load_v2_matrix(*this, GGML_FITQ2_EXPS, raw, rows, cols, up);
    }
    bool load_into(const char * raw, size_t raw_bytes, int rows, int cols,
                   void * dst_p, size_t dst_bytes, void * /*dst_aux*/, size_t aux_bytes, Mat & out) const override {
        if (!raw || !dst_p || aux_bytes != 0 || raw_bytes < sizeof(FitqMat) ||
            (reinterpret_cast<uintptr_t>(dst_p) & 15u) != 0u)
            return false;
        FitqMat peek{};
        std::memcpy(&peek, raw, sizeof peek);
        const size_t eff = (peek.slot_bytes >= sizeof(FitqMat) && peek.slot_bytes <= raw_bytes &&
                            (peek.slot_bytes % 64u) == 0u)
                               ? size_t(peek.slot_bytes)
                               : raw_bytes;
        FitqMat hdr{};
        if (!try_validate_fitq2_header(raw, eff, rows, cols, -1, 1, hdr)) return false;
        if (!try_validate_fitq2_f32_scales(raw, eff, hdr)) return false;
        if (dst_bytes < hdr.slot_bytes) return false;
        std::memcpy(dst_p, raw, hdr.slot_bytes);
        out = {dst_p, GGML_FITQ2_EXPS, rows, cols, nullptr, this, nullptr, hdr.slot_bytes};
        return true;
    }
    size_t a8_act_bytes(int cols, int tokens) const override {
        return fitq2_act_buf_bytes(cols, tokens);
    }
    A8Act a8_act_view(void * buf, int cols, int tokens) const override {
        return checked_v2_act_view(buf, cols, tokens, "FITQ2 experts");
    }
    A8Act a8_act_slice(const A8Act & a, int cols, int offset) const override {
        return checked_v2_act_slice(a, cols, offset, "FITQ2 experts");
    }
    std::vector<char> a8_input_key(const char * raw, size_t bytes) const override {
        if (!raw || bytes < sizeof(FitqSlot)) return {};
        FitqSlot hdr{};
        std::memcpy(&hdr, raw, sizeof hdr);
        if (hdr.magic != FitqSlot{}.magic || (hdr.flags & ~kFitqFlagOutSign) != (kFitqV2Flags | kFitqFlagInSign) ||
            hdr.rot_in_log2 != 7u || hdr.cols == 0 || (hdr.cols % 128u) != 0u)
            return {};
        const size_t expected_signs = size_t(hdr.cols) / 8u;
        if (hdr.sign_bytes != expected_signs || bytes < sizeof(FitqSlot) + expected_signs) return {};
        std::vector<char> key(1 + sizeof(uint32_t) + expected_signs);
        key[0] = char(0x80u | hdr.rot_in_log2);
        std::memcpy(key.data() + 1, &hdr.cols, sizeof(uint32_t));
        std::memcpy(key.data() + 1 + sizeof(uint32_t), raw + sizeof(FitqSlot), expected_signs);
        return key;
    }
    Mat load_a8_input(const std::vector<char> & raw, int cols, const Upload & up, cudaStream_t) const override {
        check_expert_support();
        const auto invalid = [](const char * field) { throw std::runtime_error(std::string("FITQ2 experts: invalid ") + field); };
        if (raw.size() < sizeof(FitqSlot)) invalid("input descriptor size");
        FitqSlot hdr{};
        std::memcpy(&hdr, raw.data(), sizeof hdr);
        if (hdr.magic != FitqSlot{}.magic) invalid("magic");
        if ((hdr.flags & ~kFitqFlagOutSign) != (kFitqV2Flags | kFitqFlagInSign)) invalid("flags");
        if (cols <= 0 || hdr.cols != uint32_t(cols) || (cols % 128) != 0) invalid("cols");
        if (hdr.rot_in_log2 != 7) invalid("rot_in_log2");
        const size_t expected_signs = size_t(cols) / 8u;
        if (hdr.sign_bytes != expected_signs) invalid("sign_bytes");
        const size_t desc_bytes = sizeof hdr + expected_signs;
        const bool standalone = hdr.slot_bytes == 0 && raw.size() == desc_bytes;
        const bool from_slot = hdr.slot_bytes == raw.size() && (hdr.slot_bytes % 64u) == 0u && raw.size() >= desc_bytes;
        if (!standalone && !from_slot) invalid("input descriptor length");
        const auto * device = static_cast<const char *>(up(raw.data(), desc_bytes));
        if (!device || (reinterpret_cast<uintptr_t>(device) & 3u) != 0u)
            throw std::runtime_error("FITQ2 experts: upload returned null or misaligned device storage");
        return {nullptr, GGML_FITQ2_EXPS, 0, cols, nullptr, this, device, hdr.rot_in_log2};
    }
    void act_a8(const Mat & m, const float * x, int n, int cols, A8Act out, cudaStream_t s) const override {
        check_expert_support();
        if (m.p || !m.meta || m.layout != 7u || m.cols <= 0 || (m.cols % 128) != 0)
            throw std::runtime_error("FITQ2 experts: act_a8 requires a shared-input descriptor from load_a8_input");
        if (cols != m.cols || n < 0) throw std::runtime_error("FITQ2 experts: activation shape differs");
        if (n) {
            if (!x) throw std::runtime_error("FITQ2 experts: null input pointer");
            if (!v2_act_ptrs_valid(out)) throw std::runtime_error("FITQ2 experts: invalid or misaligned A8 activation pointers");
            v2_activate(m, x, n, out, s);
        }
    }
    size_t expert_a8_extra_bytes(int rows, int cols, const A8ExpertRoutes & routes, bool paired) const override {
        return v2_expert_extra_bytes(rows, cols, routes, paired);
    }
    void expert_gateup_a8(const Mat & g, const Mat & u, int rows, const float * x, const A8ExpertRoutes & routes,
                          A8ExpertOutput eg, A8ExpertOutput eu, bool bf16, cudaStream_t s,
                          void * workspace, A8Act shared, void * extra_workspace) const override {
        v2_expert_gateup_a8(g, u, rows, x, routes, eg, eu, bf16, s, workspace, shared, extra_workspace);
    }
    void expert_down_a8(const Mat & d, int rows, const __half * x, const A8ExpertRoutes & routes,
                        A8ExpertOutput ed, bool bf16, cudaStream_t s,
                        void * workspace, void * extra_workspace) const override {
        v2_expert_down_a8(d, rows, x, routes, ed, bf16, s, workspace, extra_workspace);
    }
    bool expert_down_a8_bf16_clamped_relu_sqr(const Mat & d, int rows, const __nv_bfloat16 * x, float clamp_scale,
                                              const A8ExpertRoutes & routes, A8ExpertOutput ed, bool bf16,
                                              cudaStream_t s, void * workspace, void * extra_workspace) const override {
        if (!v2_s8_supported()) return false;
        v2_expert_down_a8_bf16_clamped_relu_sqr(d, rows, x, clamp_scale, routes, ed, bf16, s, workspace, extra_workspace);
        return true;
    }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                       const int * slots, int n, int topk, bool per_assignment, cudaStream_t s) const override {
        v2_expert_project_h(m, rows, x, {slots, nullptr, nullptr, n, topk}, y, per_assignment, s);
    }
    bool expert_gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                     const int * counts, const int * groups, int capacity, int experts,
                     int topk, bool per_assignment, cudaStream_t s) const override {
        if (!v2_s8_supported()) return false;
        if (capacity < 0 || experts < 0) throw std::invalid_argument("FITQ2 experts: negative capacity or experts");
        if (capacity == 0 || experts == 0) return true;
        const int64_t cap_total = int64_t(capacity) * experts;
        const int tk = std::max(1, topk);
        const int n = int((cap_total + tk - 1) / tk);
        v2_expert_project_h(m, rows, x, {nullptr, counts, groups, n, tk, experts, capacity}, y, per_assignment, s);
        return true;
    }
    void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {
        throw std::logic_error("FITQ2 expert banks require routed products");
    }
    void dequant_h(const Mat &, __half *, cudaStream_t) const override {
        throw std::logic_error("FITQ2 expert banks have no dense rows");
    }
};

class Fitq2Format final : public WeightFormat {
    uint32_t type_;
    V2TypeSpec spec_;

public:
    explicit Fitq2Format(uint32_t type) : type_(type), spec_(v2_type_spec(type)) {}
    const char * name() const override { return spec_.name; }
    Basis basis() const override { return Basis::Plain; }
    bool has_a8() const override { return v2_s8_supported(); }
    const WeightFormat * expert_format() const override { return nullptr; }
    // Inherit max_exact_cols() == max_batch_cols() == max_matvec_cols() == 8 (block-128 FP32 reduction
    // tree is bit-identical over 1..8 columns; n > 8 uses fused prefill 32-col or sm_80+ 128-col MMA).

    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const override {
        return load_v2_matrix(*this, type_, raw, rows, cols, up);
    }
    size_t a8_act_bytes(int cols, int tokens) const override {
        return fitq2_act_buf_bytes(cols, tokens);
    }
    A8Act a8_act_view(void * buf, int cols, int tokens) const override {
        return checked_v2_act_view(buf, cols, tokens, "FITQ2");
    }
    A8Act a8_act_slice(const A8Act & a, int cols, int offset) const override {
        return checked_v2_act_slice(a, cols, offset, "FITQ2");
    }
    std::vector<char> a8_input_key(const char * raw, size_t bytes) const override {
        if (!raw || bytes < sizeof(FitqMat)) return {};
        FitqMat hdr{};
        std::memcpy(&hdr, raw, sizeof hdr);
        const bool plain8 = spec_.code == kFitqCodePlain8;
        const bool rot_in_ok = plain8 ? (hdr.rot_in_log2 == 0u || hdr.rot_in_log2 == 7u) : (hdr.rot_in_log2 == 7u);
        const uint8_t want_flags = uint8_t((plain8 ? kFitqV2Plain8Flags : kFitqV2Flags) |
                                           (hdr.rot_in_log2 ? kFitqFlagInSign : 0u));
        if (hdr.magic != FitqMat{}.magic || hdr.code != spec_.code || hdr.slot_bytes != 0 ||
            !rot_in_ok || (hdr.flags & ~kFitqFlagOutSign) != want_flags) {
            return {};
        }
        if (hdr.cols == 0 || (hdr.cols % 128u) != 0u) return {};
        const size_t expected_signs = hdr.rot_in_log2 ? (size_t(hdr.cols) / 8u) : 0u;
        if (hdr.sign_bytes != expected_signs || bytes < sizeof(FitqMat) + expected_signs) return {};
        // Tag bit 0x80 distinguishes FITQ 2.0 Block-128 keys from FITQ 1.0 keys.
        std::vector<char> key(1 + sizeof(uint32_t) + expected_signs);
        key[0] = char(0x80u | hdr.rot_in_log2);
        std::memcpy(key.data() + 1, &hdr.cols, sizeof(uint32_t));
        if (expected_signs) std::memcpy(key.data() + 1 + sizeof(uint32_t), raw + sizeof(FitqMat), expected_signs);
        return key;
    }
    void act_a8(const Mat & m, const float * x, int n, int cols, A8Act out, cudaStream_t s) const override {
        if (!m.meta || m.cols <= 0 || (m.cols % 128) != 0 || cols != m.cols || n < 0)
            throw std::runtime_error("FITQ2: activation shape differs");
        if (n) {
            if (!x) throw std::runtime_error("FITQ2: null input pointer");
            if (!v2_act_ptrs_valid(out)) throw std::runtime_error("FITQ2: invalid or misaligned A8 activation pointers");
            v2_activate(m, x, n, out, s);
        }
    }
    size_t a8_workspace_bytes(const Mat & m, int tokens, bool has_shared_act) const override {
        return v2_dense_workspace_bytes(m.rows, m.cols, tokens, has_shared_act, m.layout, type_ == GGML_FITQ2_PLAIN8);
    }
    void project_a8(const Mat & m, const float * x, void * y, A8OutMode mode, int tokens, cudaStream_t s,
                    void * workspace, const A8Act * shared_act) const override {
        multiply_v2_dense(m, x, V2DenseActKind::F32, y, mode, tokens, s, workspace, shared_act);
    }
    bool project_a8_clamped_relu_sqr(const Mat & m, const float * x, void * y, A8OutMode mode, int tokens,
                                     float clamp_scale, cudaStream_t s, void * workspace) const override {
        if (!v2_s8_supported()) return false;
        multiply_v2_dense(m, x, V2DenseActKind::F32ClampedReluSqr, y, mode, tokens, s, workspace, nullptr, clamp_scale);
        return true;
    }
    bool grouped_slices_a8_supported(const Mat * slices, int groups) const override {
        if (!v2_s8_supported() || !slices || groups < 2 || groups > kV2MaxGroupedSlices) return false;
        const Mat & s0 = slices[0];
        const uint32_t rot_out = s0.layout >> 8;
        if (s0.rows <= 0 || (s0.rows & 127) != 0 || s0.cols <= 0 || (s0.cols & 127) != 0 ||
            (rot_out != 0u && rot_out != 7u))
            return false;
        const bool plain8 = type_ == GGML_FITQ2_PLAIN8;
        for (int g = 0; g < groups; ++g) {
            const Mat & m = slices[g];
            const uint32_t rot_in = m.layout & 0xFFu;
            const bool rot_in_ok = plain8 ? (rot_in == 0u || rot_in == 7u) : (rot_in == 7u);
            if (m.fmt != this || m.type != type_ || !m.p || !m.aux || !m.meta ||
                (reinterpret_cast<uintptr_t>(m.p) & 3u) != 0u ||
                (reinterpret_cast<uintptr_t>(m.aux) & 15u) != 0u ||
                (reinterpret_cast<uintptr_t>(m.meta) & 3u) != 0u ||
                m.rows != s0.rows || m.cols != s0.cols || !rot_in_ok || (m.layout >> 8) != rot_out)
                return false;
        }
        return true;
    }
    size_t grouped_slices_a8_workspace_bytes(const Mat * slices, int groups, int tokens) const override {
        if (!grouped_slices_a8_supported(slices, groups) || tokens <= 0) return 0;
        return v2_grouped_slices_workspace_bytes(slices[0].rows, slices[0].cols, groups, tokens,
                                                 slices[0].layout, type_ == GGML_FITQ2_PLAIN8);
    }
    bool grouped_slices_project_a8(const Mat * slices, int groups, const float * x, void * y, A8OutMode mode,
                                   int tokens, cudaStream_t s, void * workspace) const override {
        if (!grouped_slices_a8_supported(slices, groups) || tokens <= 0 || tokens > max_matvec_cols() || !x || !y)
            return false;
        size_t out_align = 0;
        switch (mode) {
            case A8OutMode::F32:
            case A8OutMode::BF16AsF32:  out_align = 4u; break;
            case A8OutMode::BF16:
            case A8OutMode::F16FromBf16: out_align = 2u; break;
            default: return false;
        }
        if ((reinterpret_cast<uintptr_t>(x) & 3u) != 0u || (reinterpret_cast<uintptr_t>(y) & (out_align - 1u)) != 0u)
            return false;
        const Mat & s0 = slices[0];
        const auto rw = plan_v2_dense_runtime(s0.rows, s0.cols, tokens, s0.layout,
                                              type_ == GGML_FITQ2_PLAIN8, false, groups);
        const auto & plan = rw.plan;
        const bool fused = rw.fused;
        Scratch scratch(workspace, rw.need, s);
        char * p = rw.need ? align_ptr_v2(scratch.as<char>(), 16u) : nullptr;
        const A8Act act = make_v2_act_view(p, s0.cols, groups * tokens);
        p += rw.act_b;
        auto * accum = fused ? nullptr : reinterpret_cast<float *>(p);
        const V2DenseSlices tbl = make_v2_dense_slices(slices, groups);
        v2_activate_grouped(tbl, s0.cols, x, tokens, act, s);
        spec_.mma(s0, act, tokens, plan.tile, plan.splits, accum, fused ? y : nullptr, mode, s, &tbl);
        if (!fused) {
            v2_epilogue_grouped(tbl, s0.rows, accum, y, mode, tokens, plan.splits, block_out(s0.layout), s);
        }
        scratch.release();
        return true;
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        v2_dequantize(m, out, s);
    }
    bool has_matvec_ws() const override { return v2_s8_supported(); }
    void matvec_ws(const Mat & m, const __half * x, void * y, A8OutMode mode, int n, cudaStream_t s, void * ws) const override {
        multiply_v2_dense(m, x, V2DenseActKind::F16, y, mode, n, s, ws, nullptr);
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        multiply_v2_dense(m, x, V2DenseActKind::F16, y, A8OutMode::BF16, n, s, nullptr, nullptr);
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        multiply_v2_dense(m, x, V2DenseActKind::F16, y, A8OutMode::F32, n, s, nullptr, nullptr);
    }
};

} // namespace

namespace formats {

void register_fitq2() {
    register_weight_format(GGML_FITQ2_EXPS, std::make_unique<Fitq2Experts>());
    for (uint32_t type = GGML_FITQ2_FQ3P5; type <= GGML_FITQ2_FQ5P5; ++type) {
        const uint8_t code = v2_type_spec(type).code;
        register_weight_format(type, std::make_unique<Fitq2Format>(type));
        register_host_dequant_rows(type, [type, code](const void * src, size_t src_bytes, float * dst, int64_t rows, int64_t cols) {
            if (!src || !dst || rows <= 0 || cols <= 0) throw std::runtime_error("FITQ2 host dequant: invalid arguments");
            (void) checked_v2_header(static_cast<const char *>(src), src_bytes, type, int(rows), int(cols));
            decode_mat_original(code, {static_cast<const char *>(src), src_bytes}, rows, cols, dst);
        });
    }
}

} // namespace formats
} // namespace tqllm
