// Native AMD ROCm/HIP wave32 K-quant (K4/Q4_K, K5/Q5_K, K6/Q6_K) and IQ4 (IQ4N/IQ4_XS, IQ4L/IQ4_NL)
// WeightFormat registration + K4 dense matvec/dequant instantiations (RDNA3 / RDNA4: gfx11xx / gfx12xx).
#include "kquant_hip.cuh"
#include "gguf.hpp"
#include "kpack.hpp"
#include "parallel_blocks.hpp"
#include "weight_format.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

TQLLM_HIP_INSTANTIATE_KQUANT_DENSE(KqFmt::K4)

namespace tqllm::formats {
namespace {

using tqllm_hip::kquant::KqFmt;
using tqllm_hip::kquant::kq_aux_row_bytes;
using tqllm_hip::kquant::kq_bank_col_align;
using tqllm_hip::kquant::kq_col_align;
using tqllm_hip::kquant::kq_row_bytes;

constexpr uint32_t kIdK4 = 1003u;
constexpr uint32_t kIdIq4n = 1008u;
constexpr uint32_t kIdIq4l = 1009u;
constexpr uint32_t kIdK5 = 1010u;
constexpr uint32_t kIdK6 = 1011u;

inline void repack_iq4_32(const uint8_t * qs, uint8_t * w) {
    for (int j = 0; j < 8; ++j) {
        w[j] = uint8_t((qs[2 * j] & 0x0Fu) | ((qs[2 * j + 1] & 0x0Fu) << 4));
        w[8 + j] = uint8_t((qs[2 * j] >> 4) | ((qs[2 * j + 1] >> 4) << 4));
    }
}

inline void repack_iq4xs(const uint8_t * blk, uint8_t * w, uint8_t * r) {
    std::memcpy(r, blk, 8u);
    for (int ib = 0; ib < 8; ++ib) repack_iq4_32(blk + 8 + ib * 16, w + ib * 16);
}

inline void repack_iq4nl(const uint8_t * blk, uint8_t * w, uint8_t * d) {
    std::memcpy(d, blk, 2u);
    repack_iq4_32(blk + 2, w);
}

template <KqFmt Fmt>
struct KqTraits;

template <>
struct KqTraits<KqFmt::K4> {
    static constexpr uint32_t kEngineId = kIdK4;
    static constexpr uint32_t kGgufType = GGML_Q4_K;
    static constexpr const char * kRuntimeName = "K4";
    static constexpr const char * kLoaderName = "Q4_K";
    static constexpr int kBlkElems = 256;
    static constexpr size_t kRawBlk = 144u, kWBlk = 128u, kAuxBlk = 16u;
    static void repack(const uint8_t * s, uint8_t * w, uint8_t * a) { tqllm::kpack::q4k(s, w, a); }
};

template <>
struct KqTraits<KqFmt::K5> {
    static constexpr uint32_t kEngineId = kIdK5;
    static constexpr uint32_t kGgufType = GGML_Q5_K;
    static constexpr const char * kRuntimeName = "K5";
    static constexpr const char * kLoaderName = "Q5_K";
    static constexpr int kBlkElems = 256;
    static constexpr size_t kRawBlk = 176u, kWBlk = 160u, kAuxBlk = 16u;
    static void repack(const uint8_t * s, uint8_t * w, uint8_t * a) { tqllm::kpack::q5k(s, w, a); }
};

template <>
struct KqTraits<KqFmt::K6> {
    static constexpr uint32_t kEngineId = kIdK6;
    static constexpr uint32_t kGgufType = GGML_Q6_K;
    static constexpr const char * kRuntimeName = "K6";
    static constexpr const char * kLoaderName = "Q6_K";
    static constexpr int kBlkElems = 256;
    static constexpr size_t kRawBlk = 210u, kWBlk = 192u, kAuxBlk = 20u;
    static void repack(const uint8_t * s, uint8_t * w, uint8_t * a) { tqllm::kpack::q6k(s, w, a); }
};

template <>
struct KqTraits<KqFmt::Iq4n> {
    static constexpr uint32_t kEngineId = kIdIq4n;
    static constexpr uint32_t kGgufType = GGML_IQ4_XS;
    static constexpr const char * kRuntimeName = "IQ4N";
    static constexpr const char * kLoaderName = "IQ4_XS";
    static constexpr int kBlkElems = 256;
    static constexpr size_t kRawBlk = 136u, kWBlk = 128u, kAuxBlk = 8u;
    static void repack(const uint8_t * s, uint8_t * w, uint8_t * a) { repack_iq4xs(s, w, a); }
};

template <>
struct KqTraits<KqFmt::Iq4l> {
    static constexpr uint32_t kEngineId = kIdIq4l;
    static constexpr uint32_t kGgufType = GGML_IQ4_NL;
    static constexpr const char * kRuntimeName = "IQ4L";
    static constexpr const char * kLoaderName = "IQ4_NL";
    static constexpr int kBlkElems = 32;
    static constexpr size_t kRawBlk = 18u, kWBlk = 16u, kAuxBlk = 2u;
    static void repack(const uint8_t * s, uint8_t * w, uint8_t * a) { repack_iq4nl(s, w, a); }
};

template <KqFmt Fmt>
struct KquantRuntimeHip final : ContiguousRowsWeightFormat {
    using T = KqTraits<Fmt>;
    static_assert(T::kWBlk == kq_row_bytes<Fmt>(T::kBlkElems), "KqTraits::kWBlk mismatch");
    static_assert(T::kAuxBlk == kq_aux_row_bytes<Fmt>(T::kBlkElems), "KqTraits::kAuxBlk mismatch");
    const char * name() const override { return T::kRuntimeName; }
    Basis basis() const override { return Basis::Plain; }
    void check_expert_support() const override {
        tqllm::require_bf16((std::string(T::kRuntimeName) + " weights").c_str());
    }
    int max_exact_cols() const override { return 16; }
    int max_batch_cols() const override { return 16; }
    bool has_matvec_ld() const override { return true; }
    bool has_expert_matvec() const override { return true; }
    bool has_expert_matvec2() const override { return true; }
    bool can_expert_matvec2(const Mat & a, const Mat & b, int rows) const override {
        return WeightFormat::can_expert_matvec2(a, b, rows) &&
               kq_row_bytes<Fmt>(a.cols) != 0u && rows > 0 && a.rows == b.rows && a.rows >= rows;
    }
    bool has_expert_matvec2_swiglu() const override { return true; }
    bool has_expert_dedup() const override { return true; }
    bool has_expert_matvec_dedup2_swiglu() const override { return true; }
    bool has_expert_gemm() const override { return true; }
    size_t row_bytes(int cols) const override { return kq_row_bytes<Fmt>(cols); }
    size_t aux_row_bytes(int cols) const override { return kq_aux_row_bytes<Fmt>(cols); }
    Mat load(const std::vector<char> &, int, int, const Upload &, cudaStream_t) const override {
        throw std::runtime_error(std::string(T::kRuntimeName) + " is produced by the " + T::kLoaderName + " loader");
    }
    void matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, cudaStream_t s) const override {
        tqllm_hip::kquant::dense_matvec_bf16<Fmt>(static_cast<const uint8_t *>(m.p),
                                                  static_cast<const uint8_t *>(m.aux), x, y, m.rows, m.cols, n, 0, s);
    }
    bool matvec_ld(const Mat & m, const __half * x, __nv_bfloat16 * y, int n, int ldy, cudaStream_t s) const override {
        tqllm_hip::kquant::dense_matvec_bf16<Fmt>(static_cast<const uint8_t *>(m.p),
                                                  static_cast<const uint8_t *>(m.aux), x, y, m.rows, m.cols, n, ldy, s);
        return true;
    }
    void matvec_f32(const Mat & m, const __half * x, float * y, int n, cudaStream_t s) const override {
        tqllm_hip::kquant::dense_matvec_f32<Fmt>(static_cast<const uint8_t *>(m.p),
                                                 static_cast<const uint8_t *>(m.aux), x, y, m.rows, m.cols, n, s);
    }
    void dequant_h(const Mat & m, __half * out, cudaStream_t s) const override {
        tqllm_hip::kquant::dense_dequant_h<Fmt>(static_cast<const uint8_t *>(m.p),
                                                static_cast<const uint8_t *>(m.aux), out, m.rows, m.cols, s);
    }
    void check_expert_bank(const char * op, const Mat & m, int rows, int experts, int capacity) const {
        if (m.fmt != this)
            throw std::invalid_argument(std::string(T::kRuntimeName) + ": " + op + " matrix format mismatch");
        if (experts < 0 || capacity < 0)
            throw std::invalid_argument(std::string(T::kRuntimeName) + ": " + op + " negative experts or capacity");
        if (experts > 0 && capacity > 0 && (rows <= 0 || int64_t(experts) * int64_t(rows) > int64_t(m.rows)))
            throw std::invalid_argument(std::string(T::kRuntimeName) + ": " + op + " rows exceed matrix bank");
    }
    int check_matvec_bank(const char * op, const Mat & m, int rows) const {
        if (m.fmt != this)
            throw std::invalid_argument(std::string(T::kRuntimeName) + ": " + op + " matrix format mismatch");
        if (rows <= 0 || m.rows < rows)
            throw std::invalid_argument(std::string(T::kRuntimeName) + ": " + op + " rows exceed matrix bank");
        return m.rows / rows;
    }
    int check_paired_banks(const char * op, const Mat & a, const Mat & b, int rows) const {
        if (a.fmt != this || b.fmt != this)
            throw std::invalid_argument(std::string(T::kRuntimeName) + ": " + op + " requires matching paired matrices");
        if (a.cols != b.cols)
            throw std::runtime_error(std::string(T::kRuntimeName) + ": " + op + " paired experts need equal columns");
        if (a.rows != b.rows || rows <= 0 || a.rows < rows)
            throw std::invalid_argument(std::string(T::kRuntimeName) + ": " + op + " paired bank rows mismatch or undersized");
        return a.rows / rows;
    }
    bool expert_gemm(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                     const int * counts, const int * groups, int capacity, int experts,
                     int topk, bool per_slot_input, cudaStream_t s) const override {
        check_expert_bank("expert_gemm", m, rows, experts, capacity);
        tqllm_hip::kquant::expert_gemm<Fmt>(m.p, m.aux, x, y, rows, m.cols, counts, groups, capacity, experts, topk,
                                            per_slot_input, s);
        return true;
    }
    bool expert_gemm_with_host_counts(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                                      const int * counts, const int * host_counts, const int * groups,
                                      int capacity, int experts, int topk, bool per_slot_input,
                                      cudaStream_t s) const override {
        check_expert_bank("expert_gemm_with_host_counts", m, rows, experts, capacity);
        tqllm_hip::kquant::expert_gemm_with_host_counts<Fmt>(m.p, m.aux, x, y, rows, m.cols, counts, host_counts,
                                                             groups, capacity, experts, topk, per_slot_input, s);
        return true;
    }
    bool expert_gemm_clamped_relu_sqr_h(const Mat & m, const __half * x, __half * y, int rows, float clamp_scale,
                                        const int * counts, const int * host_counts, const int * groups,
                                        int capacity, int experts, int topk, bool per_slot_input,
                                        cudaStream_t s) const override {
        check_expert_bank("expert_gemm_clamped_relu_sqr_h", m, rows, experts, capacity);
        tqllm_hip::kquant::expert_gemm_clamped_relu_sqr_h<Fmt>(m.p, m.aux, x, y, rows, m.cols, clamp_scale, counts,
                                                               host_counts, groups, capacity, experts, topk,
                                                               per_slot_input, s);
        return true;
    }
    bool expert_gemm_gateup(const Mat & g, const Mat & u, const __half * x, __half * y, int rows,
                            const int * counts, const int * groups, int capacity, int experts,
                            int topk, cudaStream_t s) const override {
        if (g.fmt != this || u.fmt != this || g.cols != u.cols || g.rows != u.rows) return false;
        check_expert_bank("expert_gemm_gateup", g, rows, experts, capacity);
        tqllm_hip::kquant::expert_gemm_gateup<Fmt>(g.p, g.aux, u.p, u.aux, x, y, rows, g.cols, counts, groups,
                                                   capacity, experts, topk, s);
        return true;
    }
    void expert_matvec(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                       const int * ids, int n, int topk, bool per_expert_input, cudaStream_t s) const override {
        const int max_experts = check_matvec_bank("expert_matvec", m, rows);
        tqllm_hip::kquant::expert_matvec<Fmt>(m.p, m.aux, x, y, rows, m.cols, max_experts, ids, n, topk,
                                              per_expert_input, s);
    }
    void expert_matvec2(const Mat & a, const Mat & b, const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                        int rows, const int * ids, int n, int topk, cudaStream_t s) const override {
        const int max_experts = check_paired_banks("expert_matvec2", a, b, rows);
        tqllm_hip::kquant::expert_matvec2<Fmt>(a.p, a.aux, b.p, b.aux, x, ya, yb, rows, a.cols, max_experts,
                                               ids, n, topk, s);
    }
    void expert_matvec2_swiglu(const Mat & g, const Mat & u, const __half * x, __half * ax,
                               int rows, const int * ids, int n, int topk, cudaStream_t s) const override {
        const int max_experts = check_paired_banks("expert_matvec2_swiglu", g, u, rows);
        tqllm_hip::kquant::expert_matvec2_swiglu<Fmt>(g.p, g.aux, u.p, u.aux, x, ax, rows, g.cols, max_experts,
                                                      ids, n, topk, s);
    }
    void expert_matvec_dedup(const Mat & m, const __half * x, __nv_bfloat16 * y, int rows,
                             const int * dmap, int groups, cudaStream_t s) const override {
        const int max_experts = check_matvec_bank("expert_matvec_dedup", m, rows);
        tqllm_hip::kquant::expert_matvec_dedup<Fmt>(m.p, m.aux, x, y, rows, m.cols, max_experts, dmap, groups, s);
    }
    void expert_matvec_dedup2(const Mat & a, const Mat & b, const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                              int rows, const int * dmap, int groups, cudaStream_t s) const override {
        const int max_experts = check_paired_banks("expert_matvec_dedup2", a, b, rows);
        tqllm_hip::kquant::expert_matvec_dedup2<Fmt>(a.p, a.aux, b.p, b.aux, x, ya, yb, rows, a.cols, max_experts,
                                                     dmap, groups, s);
    }
    void expert_matvec_dedup2_swiglu(const Mat & g, const Mat & u, const __half * x, __half * ax,
                                     int rows, const int * dmap, int groups, cudaStream_t s) const override {
        const int max_experts = check_paired_banks("expert_matvec_dedup2_swiglu", g, u, rows);
        tqllm_hip::kquant::expert_matvec_dedup2_swiglu<Fmt>(g.p, g.aux, u.p, u.aux, x, ax, rows, g.cols, max_experts,
                                                            dmap, groups, s);
    }
};

template <KqFmt Fmt>
struct KquantLoaderHip final : WeightFormat {
    using T = KqTraits<Fmt>;
    const WeightFormat * runtime_fmt = nullptr;
    explicit KquantLoaderHip(const WeightFormat * f) : runtime_fmt(f) {}
    const char * name() const override { return T::kLoaderName; }
    Basis basis() const override { return Basis::Plain; }
    const WeightFormat * runtime_expert_format() const override { return runtime_fmt; }
    void check_expert_support() const override { runtime_fmt->check_expert_support(); }
    bool has_load_into() const override { return true; }
    bool has_row_split_load_into() const override { return true; }
    size_t row_bytes(int cols) const override {
        return (cols > 0 && (cols % kq_bank_col_align<Fmt>()) == 0) ? runtime_fmt->row_bytes(cols) : 0u;
    }
    size_t aux_row_bytes(int cols) const override {
        return (cols > 0 && (cols % kq_bank_col_align<Fmt>()) == 0) ? runtime_fmt->aux_row_bytes(cols) : 0u;
    }
    // Expert-bank repacking requires cols % kq_bank_col_align<Fmt>() == 0 (256 for K4/K5/K6/IQ4N; 128 for IQ4_NL
    // matching CUDA q4.cpp and CPU cpu_iq.cpp::iq_bank_col_align).
    bool load_into(const char * raw, size_t raw_bytes, int rows, int cols,
                   void * dst_p, size_t dst_bytes, void * dst_aux, size_t aux_bytes,
                   Mat & out) const override {
        if (!raw || !dst_p || !dst_aux || rows <= 0 || cols <= 0 || (cols % kq_bank_col_align<Fmt>()) != 0)
            return false;
        const uint64_t nb = (uint64_t(rows) * uint64_t(cols)) / uint64_t(T::kBlkElems);
        const size_t max_blk = std::max({T::kRawBlk, T::kWBlk, T::kAuxBlk});
        if (nb > std::numeric_limits<size_t>::max() / max_blk) return false;
        if (raw_bytes != size_t(nb) * T::kRawBlk ||
            dst_bytes != size_t(nb) * T::kWBlk ||
            aux_bytes != size_t(nb) * T::kAuxBlk) {
            return false;
        }
        const auto * src = reinterpret_cast<const uint8_t *>(raw);
        auto * w = static_cast<uint8_t *>(dst_p);
        auto * a = static_cast<uint8_t *>(dst_aux);
        for (uint64_t b = 0; b < nb; ++b) {
            T::repack(src + size_t(b) * T::kRawBlk, w + size_t(b) * T::kWBlk, a + size_t(b) * T::kAuxBlk);
        }
        out = {dst_p, T::kEngineId, rows, cols, dst_aux, runtime_fmt};
        return true;
    }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, cudaStream_t) const override {
        if (rows <= 0 || cols <= 0 || (cols % kq_col_align<Fmt>()) != 0) {
            throw std::invalid_argument(std::string(T::kLoaderName) + ": invalid matrix shape (requires cols % " +
                                        std::to_string(kq_col_align<Fmt>()) + " == 0)");
        }
        const uint64_t nb = (uint64_t(rows) * uint64_t(cols)) / uint64_t(T::kBlkElems);
        const size_t max_blk = std::max({T::kRawBlk, T::kWBlk, T::kAuxBlk});
        if (nb > std::numeric_limits<size_t>::max() / max_blk || raw.size() != size_t(nb) * T::kRawBlk) {
            throw std::invalid_argument(std::string(T::kLoaderName) + ": tensor size does not match its shape");
        }
        std::vector<uint8_t> w(size_t(nb) * T::kWBlk);
        std::vector<uint8_t> a(size_t(nb) * T::kAuxBlk);
        tqllm::parallel_blocks(int64_t(nb), [&](int64_t b) {
            T::repack(reinterpret_cast<const uint8_t *>(raw.data()) + size_t(b) * T::kRawBlk,
                      w.data() + size_t(b) * T::kWBlk, a.data() + size_t(b) * T::kAuxBlk);
        });
        const void * p = up(w.data(), w.size());
        const void * aux = up(a.data(), a.size());
        return {p, T::kEngineId, rows, cols, aux, runtime_fmt};
    }
    void matvec(const Mat &, const __half *, __nv_bfloat16 *, int, cudaStream_t) const override {
        throw std::runtime_error(std::string(T::kLoaderName) + " is a loader; matrices run as " + T::kRuntimeName);
    }
    void dequant_h(const Mat &, __half *, cudaStream_t) const override {
        throw std::runtime_error(std::string(T::kLoaderName) + " is a loader; matrices run as " + T::kRuntimeName);
    }
};

template <KqFmt Fmt>
void register_pair() {
    auto rt = std::make_unique<KquantRuntimeHip<Fmt>>();
    const WeightFormat * rt_ptr = rt.get();
    register_weight_format(KqTraits<Fmt>::kEngineId, std::move(rt));
    register_weight_format(KqTraits<Fmt>::kGgufType, std::make_unique<KquantLoaderHip<Fmt>>(rt_ptr));
}

}  // namespace

void register_kquant_hip() {
    register_pair<KqFmt::K4>();
    register_pair<KqFmt::K5>();
    register_pair<KqFmt::K6>();
    register_pair<KqFmt::Iq4n>();
    register_pair<KqFmt::Iq4l>();
}

}  // namespace tqllm::formats
