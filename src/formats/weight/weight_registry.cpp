#include "weight_format.hpp"
#include "u4h_grouped_f32.hpp"
#include "quant_kernels.cuh"
#include "device_caps.hpp"

#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

namespace tqllm {
void WeightFormat::expert_matvec(const Mat &, const __half *, __nv_bfloat16 *, int,
                                 const int *, int, int, bool, cudaStream_t) const {
    throw std::runtime_error(std::string(name()) + ": grouped experts are unsupported");
}


void WeightFormat::expert_matvec_dedup(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows, const int * dmap,
                                       int groups, cudaStream_t s) const {
    if (u4h_id() < 0) throw std::runtime_error(std::string(name()) + ": dedup grouped experts are unsupported");
    tqllm_cuda::k_expert_matvec_dedup(u4h_id(), static_cast<const uint8_t *>(m.p), m.aux, x, y, rows, m.cols, dmap, groups, s);
}

void WeightFormat::expert_matvec_dedup2(const Mat & a, const Mat & b, const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows,
                                        const int * dmap, int groups, cudaStream_t s) const {
    if (u4h_id() < 0 || a.cols != b.cols) throw std::runtime_error(std::string(name()) + ": paired dedup experts are unsupported");
    tqllm_cuda::k_expert_matvec_dedup2(u4h_id(), static_cast<const uint8_t *>(a.p), a.aux, static_cast<const uint8_t *>(b.p), b.aux, x, ya, yb,
                                       rows, a.cols, dmap, groups, s);
}

void WeightFormat::expert_matvec2(const Mat & a, const Mat & b, const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows,
                                  const int * ids, int n, int topk, cudaStream_t s) const {
    const int id = expert_kernel_id();
    if (id < 0 || a.cols != b.cols) throw std::runtime_error(std::string(name()) + ": paired grouped experts are unsupported");
    tqllm_cuda::k_expert_matvec2(id, static_cast<const uint8_t *>(a.p), a.aux, static_cast<const uint8_t *>(b.p), b.aux, x, ya, yb,
                                 rows, a.cols, ids, n, topk, s);
}

bool WeightFormat::has_expert_matvec2_swiglu() const {
    return u4h_id() >= 0 && tqllm_cuda::k_has_expert_matvec2_swiglu(u4h_id());
}

void WeightFormat::expert_matvec2_swiglu(const Mat & a, const Mat & b, const __half * x, __half * ax, int rows,
                                         const int * ids, int n, int topk, cudaStream_t s) const {
    if (u4h_id() < 0 || a.cols != b.cols) throw std::runtime_error(std::string(name()) + ": fused paired experts are unsupported");
    tqllm_cuda::k_expert_matvec2_swiglu(u4h_id(), static_cast<const uint8_t *>(a.p), a.aux,
                                        static_cast<const uint8_t *>(b.p), b.aux, x, ax, rows, a.cols, ids, n, topk, s);
}

bool WeightFormat::has_expert_matvec_dedup2_swiglu() const {
    return u4h_id() >= 0 && tqllm_cuda::k_has_expert_matvec2_swiglu(u4h_id());
}

void WeightFormat::expert_matvec_dedup2_swiglu(const Mat & a, const Mat & b, const __half * x, __half * ax, int rows,
                                               const int * dmap, int groups, cudaStream_t s) const {
    if (u4h_id() < 0 || a.cols != b.cols) throw std::runtime_error(std::string(name()) + ": fused dedup2 experts are unsupported");
    tqllm_cuda::k_expert_matvec_dedup2_swiglu(u4h_id(), static_cast<const uint8_t *>(a.p), a.aux,
                                              static_cast<const uint8_t *>(b.p), b.aux, x, ax, rows, a.cols, dmap, groups, s);
}

void WeightFormat::matvec_f32(const Mat &, const __half *, float *, int, cudaStream_t) const {
    throw std::runtime_error(std::string("weight format ") + name() + " has no FP32-output matvec");
}

A8Act WeightFormat::a8_act_view(void *, int, int) const {
    throw std::runtime_error(std::string(name()) + ": A8 activations are unsupported");
}

A8Act WeightFormat::a8_act_slice(const A8Act &, int, int) const {
    throw std::runtime_error(std::string(name()) + ": A8 activation slicing is unsupported");
}

void WeightFormat::act_a8(const Mat &, const float *, int, int, A8Act, cudaStream_t) const {
    throw std::runtime_error(std::string(name()) + ": A8 activations are unsupported");
}

void WeightFormat::project_a8(const Mat &, const float *, void *, A8OutMode, int, cudaStream_t,
                              void *, const A8Act *) const {
    throw std::runtime_error(std::string(name()) + ": A8 projections are unsupported");
}

std::vector<char> WeightFormat::slice_host_rows(const char *, size_t, const uint32_t *, size_t) const {
    throw std::runtime_error(std::string(name()) + ": host row slicing is unsupported");
}

void WeightFormat::expert_gateup_a8(const Mat &, const Mat &, int, const float *, const A8ExpertRoutes &,
                                    A8ExpertOutput, A8ExpertOutput, bool, cudaStream_t, void *, A8Act, void *) const {
    throw std::runtime_error(std::string(name()) + ": A8 routed expert gate/up is unsupported");
}

void WeightFormat::expert_down_a8(const Mat &, int, const __half *, const A8ExpertRoutes &,
                                  A8ExpertOutput, bool, cudaStream_t, void *, void *) const {
    throw std::runtime_error(std::string(name()) + ": A8 routed expert down is unsupported");
}

void WeightFormat::expert_moe_a8_fused(const Mat &, const Mat &, const Mat &, int, int, const float *,
                                       const A8ExpertRoutes &, __nv_bfloat16 *, cudaStream_t,
                                       void *, void *, A8Act, void *) const {
    throw std::runtime_error(std::string(name()) + ": fused A8 MoE decode is unsupported");
}

void WeightFormat::validate_expert_slot(const char *, size_t, int, int) const {
    throw std::runtime_error(std::string(name()) + ": slot-based expert validation is unsupported");
}

void WeightFormat::check_expert_support() const {
    if (!has_expert_matvec() && !has_expert_a8())
        throw std::runtime_error(std::string(name()) + ": unsupported on this GPU");
}
namespace formats {  // built-in formats; a new format adds one declaration and one call below
void register_tq3_4s();
void register_q4();
void register_tq4();
void register_tqv12();
void register_tqt();
void register_fnt();
void register_tq3();
void register_i8h();
void register_gsq_q2();
void register_x3();
void register_fp();
void register_mxfp8();
void register_mxfp4();
void register_fp8t();
void register_fq4();
void register_fitq();
void register_fitq2();
}

namespace {
std::map<uint32_t, std::unique_ptr<WeightFormat>> & table() {
    static std::map<uint32_t, std::unique_ptr<WeightFormat>> t;
    return t;
}
void builtins() {
    static std::once_flag once;
    std::call_once(once, [] {
        formats::register_tq3_4s();
        formats::register_q4();
        formats::register_tq4();
        formats::register_tqv12();
        formats::register_tqt();
        formats::register_fnt();
        formats::register_tq3();
        formats::register_i8h();
        formats::register_gsq_q2();
        formats::register_x3();
        formats::register_fp();
        formats::register_mxfp8();
        formats::register_mxfp4();
        formats::register_fp8t();
        formats::register_fq4();
        formats::register_fitq();
        formats::register_fitq2();
    });
}
}  // namespace

void register_weight_format(uint32_t gguf_type, std::unique_ptr<WeightFormat> f) {
    if (!table().emplace(gguf_type, std::move(f)).second)
        throw std::runtime_error("weight format id " + std::to_string(gguf_type) + " registered twice");
}

void patch_weight_format(uint32_t gguf_type, const std::function<std::unique_ptr<WeightFormat>(std::unique_ptr<WeightFormat>)> & wrap) {
    builtins();
    const auto it = table().find(gguf_type);
    if (it == table().end()) throw std::runtime_error("weight format id " + std::to_string(gguf_type) + " is not registered: nothing to patch");
    it->second = wrap(std::move(it->second));
}

const WeightFormat * weight_format(uint32_t gguf_type) {
    builtins();
    const auto it = table().find(gguf_type);
    return it == table().end() ? nullptr : it->second.get();
}

const WeightFormat * expert_weight_format(uint32_t gguf_type) {
    const auto * f = weight_format(gguf_type);
    return f ? f->expert_format() : nullptr;
}

}  // namespace tqllm

namespace tqllm {
bool WeightFormat::grouped_matvec_f32_supported(const Mat & m, int groups, int rows_per_group,
                                                const __half * x, const float * y, const int * group_ids) const {
    Mat view = m;
    view.fmt = this;
    return u4h_grouped_matvec_f32_supported(view, groups, rows_per_group, x, y, group_ids);
}
bool WeightFormat::grouped_matvec_f32(const Mat & m, const __half * x, float * y,
                                      int groups, int rows_per_group, const int * group_ids, cudaStream_t s) const {
    Mat view = m;
    view.fmt = this;
    return u4h_grouped_matvec_f32(view, x, y, groups, rows_per_group, group_ids, s);
}
bool WeightFormat::grouped_matvec_f32_dedup(const Mat & m, const __half * x, float * y,
                                            int groups, int rows_per_group, const int * dmap, cudaStream_t s) const {
    Mat view = m;
    view.fmt = this;
    return u4h_grouped_matvec_f32_dedup(view, x, y, groups, rows_per_group, dmap, s);
}
bool WeightFormat::pair_matvec_f32(const Mat & a, const Mat & b, const __half * x,
                                   float * ya, float * yb, int n, cudaStream_t s) const {
    if (a.fmt != b.fmt || a.cols != b.cols || !a.p || !a.aux || !b.p || !b.aux || !x || !ya || !yb) return false;
    bool dt = false;
    const int id = pair_matvec_id(dt);
    if (id < 0) return false;
    return tqllm_cuda::u4h_pair_matvec_f32(id, dt, static_cast<const uint8_t *>(a.p), a.aux, a.rows, ya,
                                           static_cast<const uint8_t *>(b.p), b.aux, b.rows, yb, x, a.cols, n, s);
}
bool WeightFormat::gemm_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const {
    const int id = u4h_id();
    if (id < 0 || m.cols % 64) return false;
    return tqllm_cuda::u4h_family_gemm_f32(id, static_cast<const uint8_t *>(m.p), m.aux, x, y, m.rows, m.cols, n, s, m.rows);
}
bool WeightFormat::expert_gemm_gateup(const Mat & g, const Mat & u, const __half * x, __half * y, int rows,
                                      const int * counts, const int * groups, int capacity, int experts, int topk, cudaStream_t s) const {
    const int id = u4h_id();
    if (id != 1 && id != 4 && id != 5 && id != 6 && id != 7 && id != 10 && id != 13 && id != 14 && id != 15 && id != 18) return false;
    if (g.fmt != u.fmt || g.cols != u.cols || g.rows != u.rows) return false;
    if (id == 14 && g.cols % 128) return false;  // IQ4_NL banks of 64-column multiples: gate and up run separately
    if (!tqllm::has_mma_m16n8()) return false;  // Volta: gate and up through k_expert_gemm (volta_expert.cu)
    tqllm_cuda::k_expert_gemm_gateup(id, static_cast<const uint8_t *>(g.p), g.aux, static_cast<const uint8_t *>(u.p), u.aux, x, y, rows, g.cols,
                                     counts, groups, capacity, experts, topk, s);
    return true;
}
bool WeightFormat::gemm_i8_f32(const Mat & m, const int8_t * xq, const float * xs, const int16_t * xsum, float * y, int n, cudaStream_t s, int mode) const {
    const int id = u4h_id();
    if (id < 0 || m.cols % 64) return false;
    return tqllm_cuda::u4h_family_gemm_i8_f32(id, static_cast<const uint8_t *>(m.p), m.aux, xq, xs, xsum, y, m.rows, m.cols, n, s, m.rows, mode);
}
Mat WeightFormat::row_range(const Mat & m, int row0, int rows) const {
    const size_t rb = row_bytes(m.cols), ab = aux_row_bytes(m.cols);
    if (!rb || (m.aux && !ab) || row0 < 0 || rows <= 0 || row0 > m.rows - rows)
        throw std::invalid_argument(std::string("row range of a ") + name() + " matrix");
    Mat r = m;
    r.p = static_cast<const uint8_t *>(m.p) + size_t(row0) * rb;
    if (m.aux) r.aux = static_cast<const uint8_t *>(m.aux) + size_t(row0) * ab;
    r.rows = rows;
    return r;
}
bool ContiguousRowsWeightFormat::dequant_rows_strided(const WeightFormat & wf, const WeightFormat & stride_src,
                                                      const Mat & m, __half * out, int row0, int nrows,
                                                      int row_align, int min_col_align, cudaStream_t s) {
    if (!m.p || !out || m.rows <= 0 || m.cols <= 0 || row0 < 0 || nrows <= 0 ||
        row0 >= m.rows || nrows > m.rows - row0 || row_align <= 0 ||
        (row0 % row_align) != 0 || (nrows % row_align) != 0 ||
        (row_align > 1 && (m.rows % row_align) != 0) ||
        (min_col_align > 1 && (m.cols % min_col_align) != 0))
        return false;
    const size_t ab256 = stride_src.aux_row_bytes(256);
    if (ab256 > 0) {
        const int col_align = (stride_src.aux_row_bytes(128) == 0) ? 256
                            : (stride_src.aux_row_bytes(32) == 0)  ? 128
                            : (stride_src.aux_row_bytes(16) == 0)  ? 32 : 16;
        if ((m.cols % col_align) != 0) return false;
    }
    const size_t rb = stride_src.row_bytes(m.cols);
    const size_t ab = stride_src.aux_row_bytes(m.cols);
    if (!rb || (ab256 > 0 && (!ab || !m.aux)) || (ab256 == 0 && (m.aux || ab))) return false;
    Mat sub = m;
    sub.p = static_cast<const uint8_t *>(m.p) + size_t(row0) * rb;
    sub.aux = m.aux ? (static_cast<const uint8_t *>(m.aux) + size_t(row0) * ab) : nullptr;
    sub.rows = nrows;
    wf.dequant_h(sub, out, s);
    return true;
}
bool ContiguousRowsWeightFormat::dequant_rows_h(const Mat & m, __half * out, int row0, int nrows, cudaStream_t s) const {
    return dequant_rows_strided(*this, *this, m, out, row0, nrows, 1, 1, s);
}
}  // namespace tqllm
