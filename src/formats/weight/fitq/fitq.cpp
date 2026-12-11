#include "fitq.hpp"
#include "dequant.hpp"
#include "fitq_codec.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <cstring>
#include <span>
#include <utility>

namespace tqllm {
namespace {

using namespace fitq;

constexpr const char * kNames[] = {"FITQ T2", "FITQ T2P5", "FITQ T3", "FITQ T3P5",
                                   "FITQ T4", "FITQ T5", "FITQ T6", "FITQ PLAIN8"};

constexpr Mma kMmas[] = {mma_t2, mma_t2p5, mma_t3, mma_t3p5, mma_t4, mma_t5, mma_t6, mma_p8};

char * align_ptr(char * p, size_t align) {
    const uintptr_t u = reinterpret_cast<uintptr_t>(p);
    return p + ((align - (u & (align - 1u))) & (align - 1u));
}

void check_act_ptrs(const A8Act & act) {
    if (!act.q || !act.amax || !act.sum ||
        (reinterpret_cast<uintptr_t>(act.q) & 3u) ||
        (reinterpret_cast<uintptr_t>(act.amax) & 3u) ||
        (reinterpret_cast<uintptr_t>(act.sum) & 3u)) {
        throw std::runtime_error("FITQ: invalid or misaligned A8 activation pointers");
    }
}

size_t input_sign_bytes(int cols, uint32_t layout) {
    return block_in(layout) > 1 ? (size_t(cols) + 31) / 32 * 4 : 0;
}

// A row view advances p and aux but keeps the parent header. Recover the
// enclosing rotation blocks from its scale offset. The parent's row count is a
// multiple of the block size, so a valid slice stays in bounds.
std::pair<Mat, int> output_blocks_of(Mat m) {
    const int block = block_out(m.layout);
    if (m.type != GGML_FITQ_PLAIN8 || block == 1) return {m, 0};
    const auto scales = reinterpret_cast<uintptr_t>(m.meta) + sizeof(FitqMat) + input_sign_bytes(m.cols, m.layout);
    const int first = int((reinterpret_cast<uintptr_t>(m.aux) - scales) / sizeof(__half) % block);
    m.p = static_cast<const char *>(m.p) - size_t(first) * m.cols;
    m.aux = static_cast<const __half *>(m.aux) - first;
    m.rows = (first + m.rows + block - 1) / block * block;
    return {m, first};
}

bool use_i8_cublas(const Mat & m, int n) {
    return block_in(m.layout) > 1 && n >= 64 && (m.rows & 3) == 0 && (m.cols & 3) == 0 &&
           size_t(m.rows) * size_t(m.cols) <= (64ULL << 20);
}

A8Act make_act_view(char * base, int cols, int cap) {
    const size_t q_bytes = size_t(cap) * act_stride(cols);
    return {reinterpret_cast<int8_t *>(base),
            reinterpret_cast<float *>(base + q_bytes),
            reinterpret_cast<int *>(base + q_bytes + size_t(cap) * sizeof(float))};
}

A8Act slice_act(const A8Act & a, int cols, int off) {
    return {a.q + size_t(off) * act_stride(cols), a.amax + off, a.sum + size_t(off) * sum_stride(cols)};
}

size_t dense_workspace_bytes(const Mat & m, int n, bool has_shared_act = false);

void multiply_dense(const Mat & m, const float * x, void * y, A8OutMode mode, int n, cudaStream_t s,
                    void * workspace, const A8Act * shared_act) {
    if (shared_act) check_act_ptrs(*shared_act);
    if ((!shared_act || block_in(m.layout) == 1) && !x) throw std::runtime_error("FITQ: null input pointer");
    if (!y) throw std::runtime_error("FITQ: null output pointer");
    const size_t out_elem = a8_out_elem_bytes(mode);
    auto * y_bytes = static_cast<char *>(y);
    const size_t need = dense_workspace_bytes(m, n, shared_act != nullptr);
    Scratch scratch(workspace, need, s);
    char * ws = scratch.as<char>();
    if (block_in(m.layout) == 1) {
        matmul_original(m, x, y, false, mode, n, s, align_ptr(ws, 16u));
        scratch.release();
        return;
    }

    if (use_i8_cublas(m, n)) {
        const int cap = i8_chunk_size(m.rows, n);
        char * p = align_ptr(ws, 16u);
        auto * w8 = reinterpret_cast<int8_t *>(p);
        p += fitq_align16(size_t(m.rows) * size_t(m.cols));
        p = align_ptr(p, 256u);
        void * lt_ws = p;
        p += kLtWsBytes;
        A8Act local_act{};
        if (!shared_act) {
            local_act = make_act_view(p, m.cols, cap);
            p += fitq_act_buf_bytes(m.cols, cap);
        }
        auto * accum = reinterpret_cast<int *>(p);
        dequant_s8(m, w8, s);
        const int ldx = act_stride(m.cols);
        const size_t code = m.type - GGML_FITQ_T2;
        for (int b = 0; b < n; b += cap) {
            const int count = std::min(cap, n - b);
            A8Act act = shared_act ? slice_act(*shared_act, m.cols, b) : local_act;
            if (!shared_act) activate(m, x + size_t(b) * m.cols, count, act, s);
            if (!gemm_i8_cublas(w8, act.q, m.rows, m.cols, ldx, count, accum, lt_ws, kLtWsBytes, s)) {
                kMmas[code](m, act, count, 32, 1, accum, s);
            }
            epilogue_mode(m, act, accum, y_bytes + size_t(b) * m.rows * out_elem, mode, count, 1, s);
        }
        scratch.release();
        return;
    }

    const auto plan = plan_dense_mma(m.rows, m.cols, n, m.type == GGML_FITQ_PLAIN8,
                                     (reinterpret_cast<uintptr_t>(m.p) & 15u) == 0, block_out(m.layout) == 1);
    char * p = ws ? align_ptr(ws, 16u) : nullptr;
    A8Act local_act{};
    if (!shared_act) {
        local_act = make_act_view(p, m.cols, plan.cap);
        p += fitq_act_buf_bytes(m.cols, plan.cap);
    }
    auto * accum = plan.fused_p8 ? nullptr : reinterpret_cast<int *>(p);
    const size_t code = m.type - GGML_FITQ_T2;

    if (plan.use_p8_gemv) {
        A8Act act = shared_act ? *shared_act : local_act;
        if (!shared_act) activate(m, x, n, act, s);
        p8_gemv(m, act, n, accum, y, mode, plan.fused_p8, s);
        if (!plan.fused_p8) epilogue_mode(m, act, accum, y, mode, n, 1, s);
    } else {
        for (int b = 0; b < n; b += plan.cap) {
            const int count = std::min(plan.cap, n - b);
            A8Act act = shared_act ? slice_act(*shared_act, m.cols, b) : local_act;
            if (!shared_act) activate(m, x + size_t(b) * m.cols, count, act, s);
            kMmas[code](m, act, count, plan.tile, plan.splits, accum, s);
            epilogue_mode(m, act, accum, y_bytes + size_t(b) * m.rows * out_elem, mode, count, plan.splits, s);
        }
    }
    scratch.release();
}

size_t dense_workspace_bytes(const Mat & m, int n, bool has_shared_act) {
    if (n <= 0) return 0;
    const auto [blocks, first] = output_blocks_of(m);
    if (first || blocks.rows != m.rows) {
        const int chunk = std::min(prefill_tile(n), n);
        const size_t tmp_bytes = fitq_align16(size_t(chunk) * size_t(blocks.rows) * sizeof(float));
        return 16u + tmp_bytes + dense_workspace_bytes(blocks, chunk, has_shared_act);
    }
    if (block_in(m.layout) == 1) {
        return 16u + fitq_align16(size_t(m.rows) * size_t(m.cols) * sizeof(float));
    }
    if (use_i8_cublas(m, n)) {
        const int cap = i8_chunk_size(m.rows, n);
        return 16u + fitq_align16(size_t(m.rows) * size_t(m.cols)) + 256u + kLtWsBytes +
               (has_shared_act ? 0 : fitq_act_buf_bytes(m.cols, cap)) +
               fitq_align16(size_t(cap) * size_t(m.rows) * sizeof(int));
    }
    const bool plain8 = m.type == GGML_FITQ_PLAIN8;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(m.p) & 15u) == 0;
    return dense_mma_workspace_bytes(m.rows, m.cols, n, plain8, aligned16, block_out(m.layout) == 1, has_shared_act);
}

void project_a8_dense(const Mat & m, const float * x, void * y, A8OutMode mode, int n, cudaStream_t s,
                      void * workspace = nullptr, const A8Act * shared_act = nullptr) {
    if (n <= 0) return;
    if (shared_act) check_act_ptrs(*shared_act);
    if (!y) throw std::runtime_error("FITQ: null output pointer");
    const auto [blocks, first] = output_blocks_of(m);
    if (!first && blocks.rows == m.rows) {
        multiply_dense(m, x, y, mode, n, s, workspace, shared_act);
        return;
    }
    if ((!shared_act || block_in(blocks.layout) == 1) && !x) throw std::runtime_error("FITQ: null input pointer");
    const size_t out_elem = a8_out_elem_bytes(mode);
    const int chunk = std::min(prefill_tile(n), n);
    const size_t dst_bytes = size_t(m.rows) * out_elem, src_bytes = size_t(blocks.rows) * out_elem;
    const size_t tmp_bytes = fitq_align16(size_t(chunk) * size_t(blocks.rows) * sizeof(float));
    const size_t need = dense_workspace_bytes(m, n, shared_act != nullptr);
    Scratch scratch(workspace, need, s);
    char * aligned = align_ptr(scratch.as<char>(), 16u);
    char * tmp = aligned;
    void * inner_ws = aligned + tmp_bytes;
    auto * y_bytes = static_cast<char *>(y);
    for (int b = 0; b < n; b += chunk) {
        const int count = std::min(chunk, n - b);
        A8Act sub{};
        if (shared_act) sub = slice_act(*shared_act, m.cols, b);
        const float * x_chunk = (shared_act && block_in(blocks.layout) > 1) ? nullptr : x + size_t(b) * m.cols;
        multiply_dense(blocks, x_chunk, tmp, mode, count, s, inner_ws, shared_act ? &sub : nullptr);
        check_cuda(cudaMemcpy2DAsync(y_bytes + size_t(b) * dst_bytes, dst_bytes, tmp + size_t(first) * out_elem, src_bytes,
                                     dst_bytes, count, cudaMemcpyDeviceToDevice, s));
    }
    scratch.release();
}

FitqMat checked_header(std::span<const char> raw, uint32_t type, int rows, int cols) {
    const bool expert = type == GGML_FITQ_EXPS;
    const auto invalid = [](const char * field) { throw std::runtime_error(std::string("FITQ: invalid ") + field); };
    FitqMat hdr;
    if (!raw.data() || raw.size() < sizeof hdr) invalid("header size");
    std::memcpy(&hdr, raw.data(), sizeof hdr);
    if (hdr.magic != FitqMat{}.magic) invalid("magic");
    if (hdr.code > GGML_FITQ_PLAIN8 - GGML_FITQ_T2) invalid("code");
    if (!expert && GGML_FITQ_T2 + hdr.code != type) invalid("type/code");
    const bool plain8 = hdr.code == GGML_FITQ_PLAIN8 - GGML_FITQ_T2;
    if (rows <= 0 || hdr.rows != uint32_t(rows) || ((!plain8 || expert) && rows % 16)) invalid("rows");
    if (cols <= 0 || hdr.cols != uint32_t(cols) || cols % 16) invalid("cols");
    if (cols > 8192) throw std::runtime_error("FITQ: cols > 8192 not supported by A8 kernels");
    if (hdr.rot_in_log2 > 12 || cols % (1 << hdr.rot_in_log2)) invalid("rot_in_log2");
    if (expert && hdr.rot_in_log2 == 0) invalid("rot_in_log2 (identity-rotation experts require A16)");
    if (hdr.rot_out_log2 > (expert ? 7 : 12) || rows % (1 << hdr.rot_out_log2)) invalid("rot_out_log2");
    if (expert ? hdr.slot_bytes != raw.size() || hdr.slot_bytes % 64 : hdr.slot_bytes != 0) invalid("slot_bytes");
    for (uint32_t r : hdr.reserved) if (r != 0) invalid("reserved");
    const bool sign_in = hdr.rot_in_log2 != 0, sign_out = hdr.rot_out_log2 != 0;
    const uint32_t layout = hdr.rot_in_log2 | (uint32_t(hdr.rot_out_log2) << 8);
    uint64_t elems = 0, tile_bytes = 0;
    if (!gguf_block_layout(GGML_FITQ_T2 + hdr.code, elems, tile_bytes)) invalid("code layout");
    const uint64_t weights = uint64_t(rows) * cols;
    const uint64_t streams = plain8 ? weights : weights / elems * tile_bytes;
    if (hdr.flags != unsigned(2 * sign_in + sign_out)) invalid("flags");
    if (hdr.sign_bytes != input_sign_bytes(cols, layout)) invalid("sign_bytes");
    if (hdr.out_sign_bytes != (sign_out ? (uint64_t(rows) + 31) / 32 * 4 : 0)) invalid("out_sign_bytes");
    if (hdr.row_scale_bytes != uint64_t(rows) * 2) invalid("row_scale_bytes");
    if (hdr.stream_bytes != streams) invalid("stream_bytes");
    if (!std::isfinite(hdr.unit) || hdr.unit <= 0 || (plain8 && hdr.unit != 1)) invalid("unit");
    if (!std::isfinite(hdr.centre) || hdr.centre != fitq_code_centre(hdr.code)) invalid("centre");
    const uint64_t end = fitq_stream_offset(hdr, expert) + hdr.stream_bytes;
    if (expert ? end > raw.size() : end != raw.size()) invalid("stream offset/length");
    return hdr;
}

Mat load_matrix(const WeightFormat & format, uint32_t type, const std::vector<char> & raw,
                int rows, int cols, const Upload & up) {
    if (!has_mma_m16n8())
        throw std::runtime_error(std::string(format.name()) + " requires sm_80 or newer; use the TQ_XS GGUF");
    const auto hdr = checked_header(raw, type, rows, cols);
    const bool expert = type == GGML_FITQ_EXPS;
    const size_t scales = sizeof hdr + hdr.sign_bytes;
    const size_t end = fitq_stream_offset(hdr, false);
    const size_t stream = fitq_stream_offset(hdr, true);
    const char * device = nullptr;
    if (hdr.code == kFitqCodePlain8 && stream == end) {
        device = static_cast<const char *>(up(raw.data(), raw.size()));
    } else {
        const char * src = raw.data() + end;
        std::vector<char> repacked(expert ? raw.size() : stream + hdr.stream_bytes);
        std::memcpy(repacked.data(), raw.data(), end);
        char * dst = repacked.data() + stream;
        if (hdr.code == kFitqCodePlain8) {
            std::memcpy(dst, src, hdr.stream_bytes);
        } else {
            // File [output tile][K tile] -> [K tile][output tile].
            const int nt = rows / 16, kt = cols / 16;
            const size_t tile_bytes = hdr.stream_bytes / (size_t(nt) * kt);
            for (int k = 0; k < kt; ++k)
                for (int r = 0; r < nt; ++r)
                    std::memcpy(dst + (size_t(k) * nt + r) * tile_bytes, src + (size_t(r) * kt + k) * tile_bytes, tile_bytes);
        }
        device = static_cast<const char *>(up(repacked.data(), repacked.size()));
    }
    if (!device) throw std::runtime_error(std::string(format.name()) + ": upload returned no device storage");
    if (reinterpret_cast<uintptr_t>(device) & 15u)
        throw std::runtime_error(std::string(format.name()) + ": upload returned unaligned device storage");
    if (expert) return {device, type, rows, cols, nullptr, &format, nullptr, hdr.slot_bytes};
    const uint32_t layout = hdr.rot_in_log2 | (uint32_t(hdr.rot_out_log2) << 8);
    return {device + stream, type, rows, cols, device + scales, &format, device, layout};
}

class FitqExperts final : public WeightFormat {
public:
    const char * name() const override { return "FITQ experts"; }
    Basis basis() const override { return Basis::Plain; }
    bool has_expert_matvec() const override { return has_mma_m16n8(); }
    bool has_expert_a8() const override { return has_mma_m16n8(); }
    int max_exact_cols() const override { return 32; }
    int max_batch_cols() const override { return 32; }

    bool expert_slot_layout(uint32_t type, int rows, int cols, size_t bytes, size_t & slot) const override {
        if (type != GGML_FITQ_EXPS || rows <= 0 || rows % 16 || cols <= 0 || cols % 16 || cols > 8192 ||
            bytes <= sizeof(FitqMat) || bytes % 64 || bytes > UINT32_MAX) return false;
        slot = bytes;
        return true;
    }
    void validate_expert_slot(const char * slot, size_t bytes, int rows, int cols) const override {
        fitq::validate_expert_slot(slot, bytes, rows, cols);
    }
    void check_expert_support() const override {
        if (!has_mma_m16n8())
            throw std::runtime_error(std::string(name()) + " require sm_80 or newer; use the TQ_XS GGUF");
    }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const override {
        return load_matrix(*this, GGML_FITQ_EXPS, raw, rows, cols, up);
    }
    size_t a8_act_bytes(int cols, int tokens) const override {
        return cols > 0 && tokens > 0 ? expert_a8_bytes(cols, tokens, false) : 0;
    }
    A8Act a8_act_view(void * buf, int cols, int tokens) const override {
        if (!buf || cols <= 0 || tokens <= 0 || (reinterpret_cast<uintptr_t>(buf) & 3u))
            throw std::runtime_error("FITQ experts: invalid or misaligned A8 activation buffer");
        return expert_a8_view(buf, cols, tokens);
    }
    Mat load_a8_input(const std::vector<char> & raw, int cols, const Upload & up, cudaStream_t) const override {
        check_expert_support();
        const auto invalid = [](const char * field) { throw std::runtime_error(std::string("FITQ experts: invalid ") + field); };
        if (raw.size() < sizeof(FitqSlot)) invalid("input descriptor size");
        FitqSlot hdr{};
        std::memcpy(&hdr, raw.data(), sizeof hdr);
        if (hdr.magic != FitqSlot{}.magic) invalid("magic");
        if (cols <= 0 || hdr.cols != uint32_t(cols) || cols > 8192 || cols % 16) invalid("cols");
        if (hdr.rot_in_log2 == 0 || hdr.rot_in_log2 > 12 || cols % (1 << hdr.rot_in_log2)) invalid("rot_in_log2");
        const size_t expected_signs = input_sign_bytes(cols, hdr.rot_in_log2);
        if (hdr.sign_bytes != expected_signs) invalid("sign_bytes");
        const size_t desc_bytes = sizeof hdr + expected_signs;
        const bool standalone = hdr.slot_bytes == 0 && raw.size() == desc_bytes;
        const bool from_slot = hdr.slot_bytes == raw.size() && hdr.slot_bytes % 64 == 0 && raw.size() >= desc_bytes;
        if (!standalone && !from_slot) invalid("input descriptor length");
        const auto * device = static_cast<const char *>(up(raw.data(), desc_bytes));
        if (!device) throw std::runtime_error("FITQ experts: upload returned no device storage");
        return {nullptr, GGML_FITQ_EXPS, 0, cols, nullptr, this, device, hdr.rot_in_log2};
    }
    void act_a8(const Mat & m, const float * x, int n, int cols, A8Act out, cudaStream_t s) const override {
        check_expert_support();
        if (m.p || !m.meta || m.layout == 0 || m.layout > 12 || m.cols <= 0 || m.cols % (1u << m.layout))
            throw std::runtime_error("FITQ experts: act_a8 requires a shared-input descriptor from load_a8_input");
        if (cols != m.cols || n < 0) throw std::runtime_error("FITQ experts: activation shape differs");
        if (n) {
            check_act_ptrs(out);
            activate(m, x, n, out, s);
        }
    }
    size_t expert_a8_act_bytes(int cols, int assignments, bool paired) const override {
        return cols > 0 && assignments > 0 ? expert_a8_bytes(cols, assignments, paired) : 0;
    }
    size_t expert_a8_extra_bytes(int rows, int cols, const A8ExpertRoutes & routes, bool paired) const override {
        return expert_extra_bytes(rows, cols, routes, paired);
    }
    size_t expert_moe_a8_fused_extra_bytes(int ff, int hidden, const A8ExpertRoutes & routes) const override {
        return std::max(expert_extra_bytes(ff, hidden, routes, true),
                        expert_extra_bytes(hidden, ff, routes, false));
    }
    void expert_gateup_a8(const Mat & g, const Mat & u, int rows, const float * x, const A8ExpertRoutes & routes,
                          A8ExpertOutput eg, A8ExpertOutput eu, bool bf16, cudaStream_t s,
                          void * workspace, A8Act shared, void * extra_workspace) const override {
        fitq::expert_gateup_a8(g, u, rows, x, routes, eg, eu, bf16, s, workspace, shared, extra_workspace);
    }
    void expert_down_a8(const Mat & d, int rows, const __half * x, const A8ExpertRoutes & routes,
                        A8ExpertOutput ed, bool bf16, cudaStream_t s,
                        void * workspace, void * extra_workspace) const override {
        fitq::expert_down_a8(d, rows, x, routes, ed, bf16, s, workspace, extra_workspace);
    }
    void expert_moe_a8_fused(const Mat & g, const Mat & u, const Mat & d, int ff, int hidden, const float * x,
                             const A8ExpertRoutes & routes, __nv_bfloat16 * ed, cudaStream_t s,
                             void * gate_ws, void * down_ws, A8Act shared, void * extra_ws) const override {
        fitq::expert_moe_a8_fused(g, u, d, ff, hidden, x, routes, ed, s, gate_ws, down_ws, shared, extra_ws);
    }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                       const int * slots, int n, int topk, bool per_assignment, cudaStream_t s) const override {
        expert_project_h(m, rows, x, {slots, nullptr, nullptr, n, topk}, y, per_assignment, s);
    }
    bool expert_gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                     const int * counts, const int * groups, int capacity, int experts,
                     int topk, bool per_assignment, cudaStream_t s) const override {
        if (!has_mma_m16n8()) return false;
        const int64_t cap_total = int64_t(capacity) * experts;
        if (cap_total <= 0) return true;
        const int tk = std::max(1, topk);
        const int n = int((cap_total + tk - 1) / tk);
        expert_project_h(m, rows, x, {nullptr, counts, groups, n, tk, experts, capacity}, y, per_assignment, s);
        return true;
    }
    void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {
        throw std::logic_error("FITQ expert banks require routed products");
    }
    void dequant_h(const Mat &, __half *, cudaStream_t) const override {
        throw std::logic_error("FITQ expert banks have no dense rows");
    }
};

class FitqFormat final : public WeightFormat {
    uint32_t type_;
    bool plain8() const { return type_ == GGML_FITQ_PLAIN8; }
    size_t code() const { return type_ - GGML_FITQ_T2; }

    template<class T>
    void multiply(const Mat & m, const __half * x, T * y, int n, cudaStream_t s) const {
        const A8OutMode mode = sizeof(T) == sizeof(__nv_bfloat16) ? A8OutMode::BF16 : A8OutMode::F32;
        matmul_original(m, x, y, true, mode, n, s);
    }

    template<class Y>
    void project_half(const Mat & m, const __half * x, Y * y, int n, int tile, cudaStream_t s) const {
        if (n <= 0) return;
        const auto [blocks, first] = output_blocks_of(m);
        if (!first && blocks.rows == m.rows) {
            multiply(m, x, y, n, s);
            return;
        }
        const int chunk = std::min(tile, n);
        const size_t dst_bytes = size_t(m.rows) * sizeof(Y), src_bytes = size_t(blocks.rows) * sizeof(Y);
        Scratch scratch(size_t(chunk) * src_bytes, s);
        auto * tmp = scratch.as<Y>();
        for (int b = 0; b < n; b += chunk) {
            const int count = std::min(chunk, n - b);
            multiply(blocks, x + size_t(b) * m.cols, tmp, count, s);
            check_cuda(cudaMemcpy2DAsync(y + size_t(b) * m.rows, dst_bytes, tmp + first, src_bytes,
                                         dst_bytes, count, cudaMemcpyDeviceToDevice, s));
        }
        scratch.release();
    }

public:
    explicit FitqFormat(uint32_t type) : type_(type) {}
    const char * name() const override { return kNames[code()]; }
    Basis basis() const override { return Basis::Plain; }
    bool has_a8() const override { return has_mma_m16n8(); }
    const WeightFormat * expert_format() const override { return nullptr; }
    int max_exact_cols() const override { return 32; }
    int max_batch_cols() const override { return 32; }
    size_t row_bytes(int cols) const override { return plain8() && cols > 0 ? size_t(cols) : 0; }
    size_t aux_row_bytes(int cols) const override { return row_bytes(cols) ? sizeof(__half) : 0; }

    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const override {
        return load_matrix(*this, type_, raw, rows, cols, up);
    }

    size_t a8_act_bytes(int cols, int tokens) const override {
        return cols > 0 && tokens > 0 ? fitq_act_buf_bytes(cols, tokens) : 0;
    }
    A8Act a8_act_view(void * buf, int cols, int tokens) const override {
        if (!buf || cols <= 0 || tokens <= 0 || (reinterpret_cast<uintptr_t>(buf) & 3u))
            throw std::runtime_error("FITQ: invalid or misaligned A8 activation buffer");
        return make_act_view(static_cast<char *>(buf), cols, tokens);
    }
    std::vector<char> a8_input_key(const char * raw, size_t bytes) const override {
        if (!raw || bytes < sizeof(FitqMat)) return {};
        FitqMat hdr{};
        std::memcpy(&hdr, raw, sizeof hdr);
        if (hdr.magic != FitqMat{}.magic || hdr.code != code() || hdr.slot_bytes != 0 ||
            hdr.rot_in_log2 == 0 || hdr.rot_in_log2 > 12) return {};
        if (hdr.cols == 0 || hdr.cols > 8192 || (hdr.cols & 15u) || (hdr.cols % (1u << hdr.rot_in_log2))) return {};
        const size_t expected_signs = input_sign_bytes(int(hdr.cols), hdr.rot_in_log2);
        if (hdr.sign_bytes != expected_signs || bytes < sizeof(FitqMat) + expected_signs) return {};
        std::vector<char> key(1 + sizeof(uint32_t) + expected_signs);
        key[0] = char(hdr.rot_in_log2);
        std::memcpy(key.data() + 1, &hdr.cols, sizeof(uint32_t));
        if (expected_signs) std::memcpy(key.data() + 1 + sizeof(uint32_t), raw + sizeof(FitqMat), expected_signs);
        return key;
    }
    void act_a8(const Mat & m, const float * x, int n, int cols, A8Act out, cudaStream_t s) const override {
        if (cols != m.cols || n < 0) throw std::runtime_error("FITQ: activation shape differs");
        if (n) {
            check_act_ptrs(out);
            activate(m, x, n, out, s);
        }
    }
    size_t a8_workspace_bytes(const Mat & m, int tokens, bool has_shared_act) const override {
        return dense_workspace_bytes(m, tokens, has_shared_act);
    }
    void project_a8(const Mat & m, const float * x, void * y, A8OutMode mode, int tokens, cudaStream_t s,
                    void * workspace, const A8Act * shared_act) const override {
        project_a8_dense(m, x, y, mode, tokens, s, workspace, shared_act);
    }
    std::vector<char> slice_host_rows(const char * raw, size_t bytes, const uint32_t * ids, size_t count) const override {
        if (!plain8()) return WeightFormat::slice_host_rows(raw, bytes, ids, count);
        if ((!raw && bytes) || (!ids && count)) throw std::runtime_error("FITQ draft head: null source or row list");
        return slice_plain8_rows({raw, bytes}, {ids, count});
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        const auto [blocks, first] = output_blocks_of(m);
        if (!first && blocks.rows == m.rows) {
            dequantize(m, out, s);
            return;
        }
        Scratch scratch(size_t(blocks.rows) * m.cols * sizeof(__half), s);
        dequantize(blocks, scratch.as<__half>(), s);
        check_cuda(cudaMemcpyAsync(out, scratch.as<__half>() + size_t(first) * m.cols,
                                   size_t(m.rows) * m.cols * sizeof(__half), cudaMemcpyDeviceToDevice, s));
        scratch.release();
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        project_half(m, x, y, n, 8, s);
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        project_half(m, x, y, n, 8, s);
    }
};

} // namespace

namespace fitq {

void validate_expert_slot(const char * slot, size_t bytes, int rows, int cols) {
    (void) checked_header({slot, bytes}, GGML_FITQ_EXPS, rows, cols);
}

} // namespace fitq

namespace formats {

void register_fitq() {
    register_weight_format(GGML_FITQ_EXPS, std::make_unique<FitqExperts>());
    for (uint32_t type = GGML_FITQ_T2; type <= GGML_FITQ_PLAIN8; ++type) {
        const uint8_t code = uint8_t(type - GGML_FITQ_T2);
        register_weight_format(type, std::make_unique<FitqFormat>(type));
        register_host_dequant_rows(type, [code](const void * src, size_t src_bytes, float * dst, int64_t rows, int64_t cols) {
            if (!src && src_bytes) throw std::runtime_error("FITQ host dequant: null source");
            decode_mat_original(code, {static_cast<const char *>(src), src_bytes}, rows, cols, dst);
        });
    }
}

} // namespace formats
} // namespace tqllm
