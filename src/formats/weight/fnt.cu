// FNT weight format kernels (host side src/formats/weight/fnt.cpp; format: docs/reference/formats.md, "FNT"): the public
// entry points of every trellis code (fnt.cuh) and the 640-group instantiations; the templates are in fnt_kernels.cuh.
//
// FNT-k (k = KB = 4..7 stream bits per weight pair, k / 2 bits per weight): a tail-biting bitshift-trellis code
// (QTIP-style, V = 2 weights per step, 16-bit window, the table-free code c2 of TQT with a 16-bit window) in the
// 128-block Hadamard basis of TQ4 / TQT. Per 128 weights of a row: KB * 8 stream bytes (KB * 64 bits, little-endian bit
// order; bit index mod KB * 64: the stream wraps inside the block). Weight pair p (weights 2p, 2p + 1) reads the 16-bit
// window w = bits [p * KB, p * KB + 16) and decodes it as
//   y = (w * 0x9E3779B1 + 0x7F4A7C15) & 0xFFFF;  z = y * 0x2C1B3C6D + 0x9E3779B9;  z2 = z * 0x297A2D39 + 0x7F4A7C15;
//   h(v) = (v & 0x8FFF8FFF) ^ 0x3B603B60 (two FP16);  (weight 2p, weight 2p + 1) = FP16x2 h(z) + h(z2) (round to nearest)
// times the FP16 scale of the weight's 640-group (5 blocks). The encoder is a tail-biting Viterbi search (BlockLDLQ).
//
// 512-weight groups (types 334-337, fnt_g512.cu): the same per 512 weights (4 blocks), no group-mixed variant.
//
// Device layout (fnt.cpp load): streams [rows][cols / 128][KB * 8 bytes] and scales [rows][cols / group] FP16.
// The matrix stays in the plain basis for the engine (basis() == Plain): every kernel rotates its input itself, per
// 128-block x' = H D x / sqrt(128) (D = TQ4's signs), in shared memory, before the dot products.
//
// Exactness: all decode-type kernels (expert matvec, dedup, grouped) use one per-lane order: lane l takes pairs 2l, 2l + 1
// of each block (weights 4l .. 4l + 3), part += w * x (FMA, weight order) over the 5 blocks of a group, sum = s * part +
// sum per group, then the warp's xor butterfly 16 .. 1: the same numbers in every kernel (tests/fnt_format.cu).
#include "fnt_kernels.cuh"

namespace tqllm_cuda {

#define FNT_KB(kb, F) switch (kb) { case 4: F(4); break; case 5: F(5); break; case 6: F(6); break; default: F(7); break; }
void trellis_run_g640(const TrellisCall & k) {
    if (k.t.mix) { trellis_run_g640_mix(k); return; }
#define L(K) fntk::run_code<fntk::FntCode<K>, false>(k)
    FNT_KB(k.t.kb, L)
#undef L
}
#undef FNT_KB

namespace {
void check(const TrellisCall & k) {
    const Trellis & t = k.t;
    const bool code = (t.kb >= 4 && t.kb <= 7 && (t.group == 640 || (t.group == 512 && !t.mix))) ||
                      (t.kb == 8 && (t.group == 512 || t.group == 128) && !t.mix);  // k = 8: FNT8 512-groups, TQT 128
    if (!code || !k.w || !k.sc || !k.x || !k.y || k.rows <= 0 || k.cols <= 0 || k.cols % t.group)
        throw std::invalid_argument("trellis: invalid pointer, code or shape");
    if ((k.op == TrellisOp::MatvecBf16Pair || k.op == TrellisOp::DedupPair) && (!k.wb || !k.scb || !k.yb))
        throw std::invalid_argument("trellis: invalid paired pointer");
    if (k.op == TrellisOp::GroupedGateUp && (!k.wb || !k.scb || k.t.mix))
        throw std::invalid_argument("trellis: invalid grouped gate+up arguments");
}
void run(const TrellisCall & k) {
    check(k);
    if (k.t.group == 640) trellis_run_g640(k);
    else if (k.t.group == 512) trellis_run_g512(k);
    else trellis_run_tqt(k);
}
TrellisCall call(TrellisOp op, Trellis t, const void * w, const __half * sc, const __half * x, void * y, int rows, int cols, cudaStream_t s) {
    TrellisCall k{};
    k.op = op; k.t = t; k.w = w; k.sc = sc; k.x = x; k.y = y; k.rows = rows; k.cols = cols; k.s = s;
    k.experts = 1; k.topk = 1; k.per_expert = true;
    return k;
}
}  // namespace

void fnt_expert_matvec(Trellis t, const void * w, const __half * sc, const __half * x, __nv_bfloat16 * y, int rows, int cols,
                       int experts, const int * ids, int n, int topk, bool per_expert, cudaStream_t s) {
    if (n <= 0 || topk <= 0 || int64_t(n) * topk > 65535 || experts <= 0 || int64_t(experts) * rows > INT_MAX)
        throw std::invalid_argument("FNT: invalid expert grid");
    auto k = call(TrellisOp::MatvecBf16, t, w, sc, x, y, rows, cols, s);
    k.experts = experts; k.ids = ids; k.topk = topk; k.per_expert = per_expert; k.gy = unsigned(n * topk);
    run(k);
}
void fnt_expert_matvec_rot(Trellis t, const void * w, const __half * sc, const __half * xr, __nv_bfloat16 * y, int rows, int cols,
                           int experts, const int * ids, int n, int topk, bool per_expert, cudaStream_t s) {
    if (t.mix || n <= 0 || topk <= 0 || int64_t(n) * topk > 65535 || experts <= 0 || int64_t(experts) * rows > INT_MAX)
        throw std::invalid_argument("FNT: invalid pre-rotated expert grid");
    auto k = call(TrellisOp::MatvecBf16, t, w, sc, xr, y, rows, cols, s);
    k.experts = experts; k.ids = ids; k.topk = topk; k.per_expert = per_expert; k.pre_rotated = true; k.gy = unsigned(n * topk);
    run(k);
}
void fnt_expert_matvec2(Trellis t, const void * wa, const __half * sca, const void * wb, const __half * scb, const __half * x,
                        __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, int cols, int experts, const int * ids, int n, int topk, cudaStream_t s) {
    if (!wb || !scb || !yb || n <= 0 || topk <= 0 || int64_t(n) * topk > 65535 || experts <= 0 || int64_t(experts) * rows > INT_MAX)
        throw std::invalid_argument("FNT: invalid paired expert grid");
    auto k = call(TrellisOp::MatvecBf16Pair, t, wa, sca, x, ya, rows, cols, s);
    k.wb = wb; k.scb = scb; k.yb = yb; k.experts = experts; k.ids = ids; k.topk = topk; k.per_expert = false; k.gy = unsigned(n * topk);
    run(k);
}
void fnt_expert_matvec2_rot(Trellis t, const void * wa, const __half * sca, const void * wb, const __half * scb, const __half * xr,
                            __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, int cols, int experts, const int * ids, int n, int topk, cudaStream_t s) {
    if (t.mix || !wb || !scb || !yb || n <= 0 || topk <= 0 || int64_t(n) * topk > 65535 || experts <= 0 || int64_t(experts) * rows > INT_MAX)
        throw std::invalid_argument("FNT: invalid pre-rotated paired expert grid");
    auto k = call(TrellisOp::MatvecBf16Pair, t, wa, sca, xr, ya, rows, cols, s);
    k.wb = wb; k.scb = scb; k.yb = yb; k.experts = experts; k.ids = ids; k.topk = topk; k.per_expert = false; k.pre_rotated = true; k.gy = unsigned(n * topk);
    run(k);
}
void fnt_matvec_f32(Trellis t, const void * w, const __half * sc, const __half * x, float * y, int rows, int cols, int n, cudaStream_t s) {
    if (n <= 0 || n > 65535) throw std::invalid_argument("FNT: invalid column count");
    auto k = call(TrellisOp::MatvecF32, t, w, sc, x, y, rows, cols, s);
    k.gy = unsigned(n);
    run(k);
}
void fnt_expert_dedup(Trellis t, const void * w, const __half * sc, const __half * x, __nv_bfloat16 * y, int rows, int cols,
                      const int * dmap, int groups, cudaStream_t s) {
    if (!dmap || groups <= 0 || groups > 65535) throw std::invalid_argument("FNT: invalid dedup map");
    auto k = call(TrellisOp::Dedup, t, w, sc, x, y, rows, cols, s);
    k.experts = 0; k.dmap = dmap; k.ngroups = groups; k.gy = unsigned(std::min(groups, kDedupGridGroups));
    run(k);
}
void fnt_expert_dedup_rot(Trellis t, const void * w, const __half * sc, const __half * xr, __nv_bfloat16 * y, int rows, int cols,
                          const int * dmap, int groups, cudaStream_t s) {
    if (t.mix || !dmap || groups <= 0 || groups > 65535) throw std::invalid_argument("FNT: invalid pre-rotated dedup map");
    auto k = call(TrellisOp::Dedup, t, w, sc, xr, y, rows, cols, s);
    k.experts = 0; k.dmap = dmap; k.ngroups = groups; k.pre_rotated = true; k.gy = unsigned(std::min(groups, kDedupGridGroups));
    run(k);
}
void fnt_expert_dedup2(Trellis t, const void * wa, const __half * sca, const void * wb, const __half * scb, const __half * x,
                       __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, int cols, const int * dmap, int groups, cudaStream_t s) {
    if (!wb || !scb || !yb || !dmap || groups <= 0 || groups > 65535) throw std::invalid_argument("FNT: invalid paired dedup map");
    auto k = call(TrellisOp::DedupPair, t, wa, sca, x, ya, rows, cols, s);
    k.wb = wb; k.scb = scb; k.yb = yb; k.experts = 0; k.dmap = dmap; k.ngroups = groups; k.gy = unsigned(std::min(groups, kDedupGridGroups));
    run(k);
}
void fnt_expert_grouped(Trellis t, const void * w, const __half * sc, const __half * x, __nv_bfloat16 * y, int rows, int cols,
                        const int * counts, const int * groups, int capacity, int experts, int topk, bool per_expert, cudaStream_t s) {
    if (!counts || !groups || experts <= 0 || experts > 65535 || capacity <= 0 || int64_t(experts) * rows > INT_MAX)
        throw std::invalid_argument("FNT: invalid grouped expert dimensions");
    const unsigned ty = unsigned((capacity + fntk::kGemmTok - 1) / fntk::kGemmTok);
    if (ty > 65535) throw std::invalid_argument("FNT: grouped capacity too large");
    auto k = call(TrellisOp::Grouped, t, w, sc, x, y, rows, cols, s);
    k.counts = counts; k.groups = groups; k.capacity = capacity; k.experts = experts; k.topk = topk; k.per_expert = per_expert; k.gy = ty;
    run(k);
}
namespace fntk {
// Unconditional 128-Hadamard pre-rotation of rows [rows][cols] (sm_70 and sm_80+; safe in-place x == xr).
__global__ void rot128_rows_k(const __half * x, __half * xr, int64_t nblocks) {
    const int lane = int(threadIdx.x) & 31;
    const int64_t stride = int64_t(gridDim.x) * (blockDim.x >> 5);
    for (int64_t blk = int64_t(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5); blk < nblocks; blk += stride) {
        const int64_t off = blk * 128;
        stage_block(x + off, xr + off, lane);
    }
}
// Fused BF16 SwiGLU -> FP16 -> 128-Hadamard rotation (matches fn_swiglu_bf16_h_k + stage_block bit-for-bit).
__global__ void swiglu_bf16_h_rot128_k(const __nv_bfloat16 * __restrict__ g, const __nv_bfloat16 * __restrict__ u,
                                       __half * __restrict__ xr, int64_t nblocks) {
    const int lane = int(threadIdx.x) & 31;
    const int64_t stride = int64_t(gridDim.x) * (blockDim.x >> 5);
    for (int64_t blk = int64_t(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5); blk < nblocks; blk += stride) {
        const int64_t off = blk * 128 + 4 * lane;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = __bfloat162float(g[off + j]);
            v[j] = __half2float(__float2half_rn(__fmul_rn(__fdiv_rn(a, __fadd_rn(1.f, expf(-a))), __bfloat162float(u[off + j]))));
        }
        rot128(v, lane);
        __half2 * d2 = reinterpret_cast<__half2 *>(xr + off);
        d2[0] = __floats2half2_rn(v[0], v[1]);
        d2[1] = __floats2half2_rn(v[2], v[3]);
    }
}
}  // namespace fntk

void fnt_rot128_rows(const __half * x, __half * xr, int rows, int cols, cudaStream_t s) {
    if (!x || !xr || rows < 0 || cols <= 0 || cols % 128) throw std::invalid_argument("FNT rot128_rows: invalid shape or pointer");
    if (rows == 0) return;
    const int64_t nblocks = int64_t(rows) * (cols / 128);
    const unsigned grid = unsigned(std::min<int64_t>((nblocks + 7) / 8, 65535));
    fntk::rot128_rows_k<<<grid, 256, 0, s>>>(x, xr, nblocks);
}
void fnt_swiglu_bf16_h_rot128(const __nv_bfloat16 * g, const __nv_bfloat16 * u, __half * xr, int rows, int cols, cudaStream_t s) {
    if (!g || !u || !xr || rows < 0 || cols <= 0 || cols % 128) throw std::invalid_argument("FNT swiglu_bf16_h_rot128: invalid shape or pointer");
    if (rows == 0) return;
    const int64_t nblocks = int64_t(rows) * (cols / 128);
    const unsigned grid = unsigned(std::min<int64_t>((nblocks + 7) / 8, 65535));
    fntk::swiglu_bf16_h_rot128_k<<<grid, 256, 0, s>>>(g, u, xr, nblocks);
}
void fnt_expert_grouped_rot(Trellis t, const void * w, const __half * sc, const __half * xr, __nv_bfloat16 * y, int rows, int cols,
                            const int * counts, const int * groups, int capacity, int experts, int topk, bool per_expert, cudaStream_t s) {
    if (!counts || !groups || experts <= 0 || experts > 65535 || capacity <= 0 || int64_t(experts) * rows > INT_MAX)
        throw std::invalid_argument("FNT: invalid grouped expert dimensions");
    const unsigned ty = unsigned((capacity + fntk::kGemmTok - 1) / fntk::kGemmTok);
    if (ty > 65535) throw std::invalid_argument("FNT: grouped capacity too large");
    auto k = call(TrellisOp::Grouped, t, w, sc, xr, y, rows, cols, s);
    k.counts = counts; k.groups = groups; k.capacity = capacity; k.experts = experts; k.topk = topk; k.per_expert = per_expert; k.pre_rotated = true; k.gy = ty;
    run(k);
}
void fnt_expert_grouped_gateup_rot(Trellis t, const void * wg, const __half * scg, const void * wu, const __half * scu,
                                   const __half * xr, __half * y, int rows, int cols,
                                   const int * counts, const int * groups, int capacity, int experts, int topk, cudaStream_t s) {
    if (!wu || !scu || !counts || !groups || experts <= 0 || experts > 65535 || capacity <= 0 || topk <= 0 || int64_t(experts) * rows > INT_MAX)
        throw std::invalid_argument("FNT: invalid grouped gate+up expert dimensions");
    if ((capacity + 15) / 16 > 65535) throw std::invalid_argument("FNT: grouped gate+up capacity too large");
    auto k = call(TrellisOp::GroupedGateUp, t, wg, scg, xr, y, rows, cols, s);
    k.wb = wu; k.scb = scu; k.counts = counts; k.groups = groups; k.capacity = capacity; k.experts = experts; k.topk = topk; k.per_expert = false; k.pre_rotated = true;
    run(k);
}
void fnt_dequant_h(Trellis t, const void * w, const __half * sc, __half * out, int rows, int cols, cudaStream_t s) {
    run(call(TrellisOp::Dequant, t, w, sc, out, out, rows, cols, s));
}
}  // namespace tqllm_cuda
