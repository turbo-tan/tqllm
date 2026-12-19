#pragma once
// CPU expert matvec for K-quant GGUF rows (Q2_K .. Q6_K): GLM-5.3-Flash GSQ-RCO's experts and the Qwen3.6 MoE K-quant ones, so a
// missed expert runs on the CPU straight from the mapped GGUF bytes (no re-pack, no copy over PCIe).
// x is quantised once to int8 per 256-value block (Xq); each row is an int8 dot on the codes (AVX2 maddubs / madd where
// the CPU has it, a scalar loop otherwise) with the K-quant scales and mins applied per sub-block. Lossy only by the int8
// activation, as the GPU's quantised-activation paths are. Single-threaded: callers split rows. tests/cpu_kquant.cpp.
#include <cstdint>
#include <vector>

namespace tqllm { namespace cpu {

// x quantised per `block` values (256; 32 only for Q8_0 / MXFP4 / NVFP4): q[k], d[k / block] (x = q * d), sums of q per 16 values
// (the K-quant min terms); qk: q in the nibble order of the native K4 / K5 / K6 codes (per 64 values: the low nibbles' 32
// values, then the high nibbles')
struct Xq {
    int cols = 0, block = 256;
    std::vector<int8_t> q, qk;
    std::vector<float> d;
    std::vector<int16_t> sum16;
    // Pre-packed 2-block MXFP4 activation layout (populated when pack_mxfp4 && block == 32 && cols % 64 == 0):
    // avoids re-packing xs_lo/xs_hi/xa_lo/xa_hi on every 64-row work tile in mxfp4_split_matmul_fma.
    std::vector<int8_t> mx_slo, mx_shi;
    std::vector<uint8_t> mx_alo, mx_ahi;
};
void quantize_x(const float * x, int cols, Xq & out, int block = 256, bool fill_qk = true,
                bool pack_mxfp4 = false);  // block 32 only for Q8_0/MXFP4/NVFP4/IQ4_NL
// Split preparation + disjoint range quantization for multi-threaded callers (e.g. parallel SwiGLU + quantize).
void quantize_x_prepare(Xq & out, int cols, int block = 256, bool pack_mxfp4 = false);
void quantize_x_range(const float * x, int col0, int len, Xq & out);

// GGML type ids: Q8_0 8, Q2_K 10, Q3_K 11, Q4_K 12, Q5_K 13, Q6_K 14, MXFP4 39 (per 32: 1 B E8M0 + 16 B E2M1),
// NVFP4 40 (ggml's: per 64, 4 UE4M3 scales; no K-quant mins).
// Engine ids of the native layouts the Q4_K / Q5_K / Q6_K loaders produce (src/formats/weight/kpack.hpp): K4 1003, K5 1010,
// K6 1011, codes in W and the per-256 header (K4 / K5: the GGUF block's 16 bytes; K6: 16 int8 scales + FP16 d + 2 pad) in
// aux. They give bit-identical results to the GGUF block of the same values: the pinned host-expert set is read in place.
constexpr uint32_t kK4 = 1003, kK5 = 1010, kK6 = 1011, kQ8e = 1020, kMxfp4Split = 1039;
constexpr int kMoeCpuMaxHidden = 8192;
constexpr int kMoeCpuMaxFf = 4096;

// Pure-CPU format traits shared by MoeCpuPool, cpu_kquant, and model planners (no CUDA headers).
inline constexpr bool kq_gguf_supported(uint32_t type) {
    return type == 8 || (type >= 10 && type <= 14) || type == 39 || type == 40;
}
inline constexpr int kq_col_align(uint32_t type) {
    return (type == 8 || type == 39 || type == kQ8e || type == kMxfp4Split) ? 32 : (type == 40 ? 64 : 256);
}
inline constexpr int kq_act_block(uint32_t type) {
    return (type == 8 || type == 39 || type == 40 || type == kQ8e || type == kMxfp4Split) ? 32 : 256;
}
inline constexpr bool kq_needs_qk(uint32_t type) {
    return type == kK4 || type == kK5 || type == kK6;
}
inline constexpr int64_t kq_gguf_row_bytes(uint32_t type, int cols) {
    if (cols <= 0 || (cols % kq_col_align(type)) != 0) return 0;
    if (type == 8) return int64_t(cols / 32) * 34;
    if (type == 39) return int64_t(cols / 32) * 17;
    if (type == 40) return int64_t(cols / 64) * 36;
    const int64_t bb = type == 10 ? 84 : type == 11 ? 110 : type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210 : 0;
    return int64_t(cols / 256) * bb;
}

bool kq_supported(uint32_t type);
int64_t kq_row_bytes(uint32_t type, int cols);
int64_t kq_aux_row_bytes(uint32_t type, int cols);  // 0: the GGUF layouts keep their scales inside the block
// y[r] = dot(row r of W, x) for rows [r0, r1); W is rows x cols in the layout of `type` (aux: K4 / K5 / K6 headers)
void kq_matvec(uint32_t type, const uint8_t * W, const uint8_t * aux, int cols, const Xq & x, int r0, int r1, float * y);
// m activations at once (prompt chunks / verify batches): y[j][r - r0] = dot(row r, x[j]), each block unpacked once;
// for every j exactly kq_matvec's result (same integer sums, same float steps in the same order).
void kq_matmul(uint32_t type, const uint8_t * W, const uint8_t * aux, int cols, const Xq * const * x, int m, int r0, int r1, float * const * y);
inline void kq_matmul(uint32_t type, const uint8_t * W, int cols, const Xq * const * x, int m, int r0, int r1, float * const * y) {
    kq_matmul(type, W, nullptr, cols, x, m, r0, r1, y);
}
// the same with the portable loop (reference, and the path on CPUs without AVX2)
void kq_matvec_scalar(uint32_t type, const uint8_t * W, const uint8_t * aux, int cols, const Xq & x, int r0, int r1, float * y);
inline void kq_matvec(uint32_t type, const uint8_t * W, int cols, const Xq & x, int r0, int r1, float * y) {
    kq_matvec(type, W, nullptr, cols, x, r0, r1, y);
}
inline void kq_matvec_scalar(uint32_t type, const uint8_t * W, int cols, const Xq & x, int r0, int r1, float * y) {
    kq_matvec_scalar(type, W, nullptr, cols, x, r0, r1, y);
}

// Column-major split MXFP4 helpers for sparse non-negative activations (e.g. ClampedReluSqr down projection):
//   W_col [cols][rows/2]: per column f and 32-row chunk rb, 16 B with low nibbles = rows rb*32..+15, high = +16..+31.
//   A_col [cols/32][rows]: E8M0 scale byte per (fb = f/32, row r), contiguous along r.
// Exact same total byte size as row-major split MXFP4 (bit-exact lossless layout transpose).
void mxfp4_raw_to_col(const uint8_t * raw, int rows, int cols, uint8_t * dst_w, uint8_t * dst_aux);
// Row-slice variant for parallel part-loaders: `raw_slice` starts at row `r0` (length (r1 - r0) * (cols / 32) * 17 B),
// writing disjoint rows [r0, r1) (multiples of 32) into full-matrix `dst_w` / `dst_aux` of height `total_rows`.
void mxfp4_raw_to_col_rows(const uint8_t * raw_slice, int total_rows, int cols, int r0, int r1,
                           uint8_t * dst_w, uint8_t * dst_aux);

struct SparseMxfp4Act {
    static constexpr int kMaxN = 4;
    struct Grp {
        int fb = 0;
        int beg = 0;
        int cnt = 0;
        float a_sc[kMaxN] = {};
    };
    int n = 0;
    int cols = 0;
    int n_grp = 0;
    int n_tot = 0;
    std::vector<Grp> grps;
    std::vector<int> acols;
    std::vector<uint8_t> aq;  // [kMaxN * cols], token j at j * cols + ai
};

// Pre-scan & quantize n (1..4) non-negative activation vectors [cols] per 32-col MXFP4 group to uint8 [0..255],
// recording only columns with at least one positive value across the n tokens.
void build_sparse_mxfp4_act(int n, int cols, const float * const * act, SparseMxfp4Act & out);

// Compute y[j][r - r0] = sum_{active f} dequant(W_col, A_col)[r, f] * act[j][f] for r in [r0, r1) (r0, r1 % 32 == 0).
void mxfp4_col_sparse_matmul(const uint8_t * W_col, const uint8_t * A_col, int rows, int cols,
                             const SparseMxfp4Act & sa, int r0, int r1, float * const * y);

// Fast AVX2+FMA split MXFP4 matmul (256-bit 2-block loads, vector E8M0, vector FP32 FMA accumulation).
// Within ~1e-6 relative FP32 rounding of kq_matmul(kMxfp4Split, ...); falls back to kq_matmul for unsupported shapes.
void mxfp4_split_matmul_fma(const uint8_t * W, const uint8_t * aux, int cols, const Xq * const * x,
                            int m, int r0, int r1, float * const * y);

}}  // namespace tqllm::cpu
