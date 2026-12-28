// FNT weight format kernels (host side src/formats/weight/fnt.cpp; format: docs/reference/formats.md, "FNT"): the public
// entry points of every trellis code (fnt.cuh) and the 640-group instantiations; the templates are in fnt_kernels.cuh.
//
// FNT-k (k = KB = 2..7 stream bits per weight pair, k / 2 bits per weight): a tail-biting bitshift-trellis code
// (QTIP-style, V = 2 weights per step, 16-bit window, the table-free code c2 of TQT with a 16-bit window) in the
// 128-block Hadamard basis of TQ4 / TQT. Per 128 weights of a row: KB * 8 stream bytes (KB * 64 bits, little-endian bit
// order; bit index mod KB * 64: the stream wraps inside the block). Weight pair p (weights 2p, 2p + 1) reads the 16-bit
// window w = bits [p * KB, p * KB + 16) and decodes it as
//   y = (w * 0x9E3779B1 + 0x7F4A7C15) & 0xFFFF;  z = y * 0x2C1B3C6D + 0x9E3779B9;  z2 = z * 0x297A2D39 + 0x7F4A7C15;
//   h(v) = (v & 0x8FFF8FFF) ^ 0x3B603B60 (two FP16);  (weight 2p, weight 2p + 1) = FP16x2 h(z) + h(z2) (round to nearest)
// times the FP16 scale of the weight's 640-group (5 blocks). The encoder is a tail-biting Viterbi search (BlockLDLQ).
//
// 512- and 768-weight groups (fnt_g512.cu, fnt_g768.cu): the same per 4 or 6 blocks, no group-mixed variant.
//
// Device layout (fnt.cpp load): streams [rows][cols / 128][KB * 8 bytes] and scales [rows][cols / group] FP16.
// The matrix stays in the plain basis for the engine (basis() == Plain): every kernel rotates its input itself, per
// 128-block x' = H D x / sqrt(128) (D = TQ4's signs), in shared memory, before the dot products.
//
// Exactness: all decode-type kernels (expert matvec, dedup, grouped) use one per-lane order: lane l takes pairs 2l, 2l + 1
// of each block (weights 4l .. 4l + 3), part += w * x (FMA, weight order) over the 5 blocks of a group, sum = s * part +
// sum per group, then the warp's xor butterfly 16 .. 1: the same numbers in every kernel (tests/fnt_format.cu).
#include "fnt_kernels.cuh"
#include <cublas_v2.h>
#include <algorithm>
#include <mutex>
#include <vector>

namespace tqllm_cuda {

#define FNT_KB(kb, F) switch (kb) { case 2: F(2); break; case 3: F(3); break; case 4: F(4); break; case 5: F(5); break; case 6: F(6); break; default: F(7); break; }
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
    const bool code = (t.kb >= 2 && t.kb <= 7 && !(t.mix && t.kb < 4) && (t.group == 640 || (t.group == 512 && !t.mix))) ||
                      (t.kb == 8 && t.group == 512 && !t.mix) || (t.kb >= 2 && t.kb <= 5 && t.group == 768 && !t.mix) ||
                      ((t.kb == 4 || t.kb == 6 || t.kb == 8) && t.group == 128 && !t.mix);  // TQT2 / TQT3 / TQT 128-groups
    const bool slots = t.slots() && (t.group == 512 || t.group == 768) && !t.mix && (t.stride || t.at) && t.stride % 16 == 0;
    if (!(code || slots) || !k.w || (!k.sc && !slots) || (k.op != TrellisOp::DequantRot && !k.x) || !k.y || k.rows <= 0 || k.cols <= 0 || k.cols % t.group)
        throw std::invalid_argument("trellis: invalid pointer, code or shape");
    if ((k.op == TrellisOp::MatvecBf16Pair || k.op == TrellisOp::DedupPair || k.op == TrellisOp::MatvecBf16PairSwiglu) && (!k.wb || (!k.scb && !slots) || (k.op != TrellisOp::MatvecBf16PairSwiglu && !k.yb)))
        throw std::invalid_argument("trellis: invalid paired pointer");
    if (k.op == TrellisOp::GroupedGateUp && (!k.wb || (!k.scb && !slots) || k.t.mix))
        throw std::invalid_argument("trellis: invalid grouped gate+up arguments");
}
void run(const TrellisCall & k) {
    check(k);
    if (k.t.slots()) k.t.group == 768 ? trellis_run_slots768(k) : trellis_run_slots(k);
    else if (k.t.group == 640) trellis_run_g640(k);
    else if (k.t.group == 512) trellis_run_g512(k);
    else if (k.t.group == 768) trellis_run_g768(k);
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
    if (!wb || (!scb && !t.slots()) || !yb || n <= 0 || topk <= 0 || int64_t(n) * topk > 65535 || experts <= 0 || int64_t(experts) * rows > INT_MAX)
        throw std::invalid_argument("FNT: invalid paired expert grid");
    auto k = call(TrellisOp::MatvecBf16Pair, t, wa, sca, x, ya, rows, cols, s);
    k.wb = wb; k.scb = scb; k.yb = yb; k.experts = experts; k.ids = ids; k.topk = topk; k.per_expert = false; k.gy = unsigned(n * topk);
    run(k);
}
void fnt_expert_matvec2_swiglu(Trellis t, const void * wa, const __half * sca, const void * wb, const __half * scb, const __half * x,
                               __half * yh, int rows, int cols, int experts, const int * ids, int n, int topk, cudaStream_t s) {
    if (!wb || (!scb && !t.slots()) || !yh || !ids || n <= 0 || topk <= 0 || int64_t(n) * topk > 65535 || experts <= 0 || int64_t(experts) * rows > INT_MAX)
        throw std::invalid_argument("FNT: invalid paired swiglu expert grid");
    auto k = call(TrellisOp::MatvecBf16PairSwiglu, t, wa, sca, x, yh, rows, cols, s);
    k.wb = wb; k.scb = scb; k.experts = experts; k.ids = ids; k.topk = topk; k.per_expert = false; k.gy = unsigned(n * topk);
    run(k);
}
void fnt_expert_matvec2_rot(Trellis t, const void * wa, const __half * sca, const void * wb, const __half * scb, const __half * xr,
                            __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, int cols, int experts, const int * ids, int n, int topk, cudaStream_t s) {
    if (t.mix || !wb || (!scb && !t.slots()) || !yb || n <= 0 || topk <= 0 || int64_t(n) * topk > 65535 || experts <= 0 || int64_t(experts) * rows > INT_MAX)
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
void fnt_matvec_f32_rot(Trellis t, const void * w, const __half * sc, const __half * xr, float * y, int rows, int cols, int n, cudaStream_t s) {
    if (n <= 0 || n > 65535) throw std::invalid_argument("FNT: invalid column count");
    auto k = call(TrellisOp::MatvecF32Rot, t, w, sc, xr, y, rows, cols, s);
    k.pre_rotated = true; k.gy = unsigned(n);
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
    if (!wb || (!scb && !t.slots()) || !yb || !dmap || groups <= 0 || groups > 65535) throw std::invalid_argument("FNT: invalid paired dedup map");
    auto k = call(TrellisOp::DedupPair, t, wa, sca, x, ya, rows, cols, s);
    k.wb = wb; k.scb = scb; k.yb = yb; k.experts = 0; k.dmap = dmap; k.ngroups = groups; k.gy = unsigned(std::min(groups, kDedupGridGroups));
    run(k);
}
void fnt_expert_dedup2_rot(Trellis t, const void * wa, const __half * sca, const void * wb, const __half * scb, const __half * xr,
                           __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, int cols, const int * dmap, int groups, cudaStream_t s) {
    if (t.mix || !wb || (!scb && !t.slots()) || !yb || !dmap || groups <= 0 || groups > 65535) throw std::invalid_argument("FNT: invalid pre-rotated paired dedup map");
    auto k = call(TrellisOp::DedupPair, t, wa, sca, xr, ya, rows, cols, s);
    k.wb = wb; k.scb = scb; k.yb = yb; k.experts = 0; k.dmap = dmap; k.ngroups = groups; k.pre_rotated = true; k.gy = unsigned(std::min(groups, kDedupGridGroups));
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
    if (!wu || (!scu && !t.slots()) || !counts || !groups || experts <= 0 || experts > 65535 || capacity <= 0 || topk <= 0 || int64_t(experts) * rows > INT_MAX)
        throw std::invalid_argument("FNT: invalid grouped gate+up expert dimensions");
    if ((capacity + 15) / 16 > 65535) throw std::invalid_argument("FNT: grouped gate+up capacity too large");
    auto k = call(TrellisOp::GroupedGateUp, t, wg, scg, xr, y, rows, cols, s);
    k.wb = wu; k.scb = scu; k.counts = counts; k.groups = groups; k.capacity = capacity; k.experts = experts; k.topk = topk; k.per_expert = false; k.pre_rotated = true;
    run(k);
}
void fnt_dequant_h(Trellis t, const void * w, const __half * sc, __half * out, int rows, int cols, cudaStream_t s) {
    run(call(TrellisOp::Dequant, t, w, sc, out, out, rows, cols, s));
}

namespace {
__global__ void fnt_gather_x_rot_k(const __half * __restrict__ pf_xr, const int * __restrict__ groups, int cap, int topk,
                                   const int * __restrict__ d_slots, const int * __restrict__ d_offs,
                                   const int * __restrict__ d_cnts, __half * __restrict__ X_g, int h) {
    const int ei = int(blockIdx.y), t = int(blockIdx.x);
    if (t >= d_cnts[ei]) return;
    const int a = __ldg(groups + int64_t(d_slots[ei]) * cap + t);
    const uint4 * src = reinterpret_cast<const uint4 *>(pf_xr + int64_t(a / topk) * h);
    uint4 * dst = reinterpret_cast<uint4 *>(X_g + int64_t(d_offs[ei] + t) * h);
    for (int i = int(threadIdx.x); i < h / 8; i += int(blockDim.x)) dst[i] = __ldg(src + i);
}
__global__ void fnt_swiglu_rot128_k(const float * __restrict__ Y_gu, const int * __restrict__ d_offs,
                                    const int * __restrict__ d_cnts, __half * __restrict__ X_dn, int ff) {
    const int ei = int(blockIdx.y), t = int(blockIdx.x);
    if (t >= d_cnts[ei]) return;
    const int warp = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31, nwarps = int(blockDim.x) >> 5;
    const float * row = Y_gu + int64_t(d_offs[ei] + t) * (2 * ff);
    __half * dst = X_dn + int64_t(d_offs[ei] + t) * ff;
    for (int b = warp; b < ff / 128; b += nwarps) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float g = row[b * 128 + 4 * lane + j], u = row[ff + b * 128 + 4 * lane + j];
            v[j] = (g / (1.f + expf(-g))) * u;
        }
        fntk::rot128(v, lane);
        __half2 * out = reinterpret_cast<__half2 *>(dst + b * 128 + 4 * lane);
        out[0] = __floats2half2_rn(v[0], v[1]);
        out[1] = __floats2half2_rn(v[2], v[3]);
    }
}
__global__ void fnt_scatter_bf16_k(const float * __restrict__ Y_dn, const int * __restrict__ groups, int cap,
                                   const int * __restrict__ d_slots, const int * __restrict__ d_offs,
                                   const int * __restrict__ d_cnts, __nv_bfloat16 * __restrict__ pf_ed, int h) {
    const int ei = int(blockIdx.y), t = int(blockIdx.x);
    if (t >= d_cnts[ei]) return;
    const int a = __ldg(groups + int64_t(d_slots[ei]) * cap + t);
    const float4 * src = reinterpret_cast<const float4 *>(Y_dn + int64_t(d_offs[ei] + t) * h);
    __nv_bfloat16 * dst = pf_ed + int64_t(a) * h;
    for (int i = int(threadIdx.x); i < h / 4; i += int(blockDim.x)) {
        const float4 v = __ldg(src + i);
        dst[4 * i] = __float2bfloat16_rn(v.x);
        dst[4 * i + 1] = __float2bfloat16_rn(v.y);
        dst[4 * i + 2] = __float2bfloat16_rn(v.z);
        dst[4 * i + 3] = __float2bfloat16_rn(v.w);
    }
}
}  // namespace

bool fnt_volta_prefill_pass(void * cublas_handle,
                            Trellis cg, const void * wg, const __half * scg,
                            Trellis cu, const void * wu, const __half * scu,
                            Trellis cd, const void * wd, const __half * scd,
                            const __half * xr, __nv_bfloat16 * ed,
                            int ff, int h, int topk,
                            const int * counts_host, const int * groups_dev, int cap, int W, cudaStream_t s) {
    if (tqllm::has_mma_m16n8() || !cublas_handle || !wg || !scg || !wu || !scu || !wd || !scd || !xr || !ed || !counts_host || !groups_dev)
        return false;
    if (cg.mix || cu.mix || cd.mix || ff % 128 || h % 128 || h % cg.group || h % cu.group || ff % cd.group || W <= 0 || cap <= 0)
        return false;
    std::vector<int> act;
    act.reserve(size_t(W));
    for (int sl = 0; sl < W; ++sl) {
        if (counts_host[sl] > 0) act.push_back(sl);
    }
    if (act.empty()) return false;
    std::sort(act.begin(), act.end(), [&](int a, int b) { return counts_host[a] < counts_host[b]; });

    // Run each expert at its exact count (step = 1) and without a batch-average cut-off so hot-bank vs
    // staging-borrowed expert partitions never change cuBLAS N-tiling or split passes onto a different kernel.
    constexpr int B = 32;
    int max_chunk_sum = 0;
    for (size_t c0 = 0; c0 < act.size(); c0 += B) {
        int sum = 0;
        const size_t c1 = std::min(act.size(), c0 + size_t(B));
        for (size_t i = c0; i < c1; ++i) sum += counts_host[act[i]];
        max_chunk_sum = std::max(max_chunk_sum, sum);
    }
    const int k_max = std::min<int>(B, int(act.size()));
    const size_t w_bytes = std::max(size_t(k_max) * 2 * size_t(ff) * h, size_t(k_max) * size_t(h) * ff) * sizeof(__half);
    const size_t xdn_bytes = size_t(max_chunk_sum) * size_t(ff) * sizeof(__half);
    const size_t io_bytes = std::max(size_t(max_chunk_sum) * (size_t(h) * sizeof(__half) + size_t(2 * ff) * sizeof(float)),
                                     size_t(max_chunk_sum) * size_t(h) * sizeof(float));

    __half * W_buf = nullptr;
    __half * X_dn = nullptr;
    char * io_buf = nullptr;
    int * d_meta = nullptr;
    const void ** d_ptrs = nullptr;
    if (cudaMallocAsync(&W_buf, w_bytes, s) != cudaSuccess ||
        cudaMallocAsync(&X_dn, xdn_bytes, s) != cudaSuccess ||
        cudaMallocAsync(&io_buf, io_bytes, s) != cudaSuccess ||
        cudaMallocAsync(&d_meta, size_t(3 * k_max) * sizeof(int), s) != cudaSuccess ||
        cudaMallocAsync(&d_ptrs, size_t(3 * k_max) * sizeof(void *), s) != cudaSuccess) {
        if (W_buf) cudaFreeAsync(W_buf, s);
        if (X_dn) cudaFreeAsync(X_dn, s);
        if (io_buf) cudaFreeAsync(io_buf, s);
        if (d_meta) cudaFreeAsync(d_meta, s);
        if (d_ptrs) cudaFreeAsync(d_ptrs, s);
        (void) cudaGetLastError();
        return false;
    }

    static std::mutex pin_mu;
    const std::lock_guard<std::mutex> lk(pin_mu);
    struct Pin {
        int * meta = nullptr;
        void ** ptrs = nullptr;
        Pin() {
            cudaHostAlloc(&meta, size_t(3 * B) * sizeof(int), cudaHostAllocDefault);
            cudaHostAlloc(&ptrs, size_t(3 * B) * sizeof(void *), cudaHostAllocDefault);
        }
        ~Pin() { if (meta) cudaFreeHost(meta); if (ptrs) cudaFreeHost(ptrs); }
    };
    static Pin pin;
    static cudaEvent_t pin_done = [] { cudaEvent_t e = nullptr; cudaEventCreateWithFlags(&e, cudaEventDisableTiming); return e; }();

    cublasHandle_t handle = static_cast<cublasHandle_t>(cublas_handle);
    cublasSetStream(handle, s);
    __half * X_g = reinterpret_cast<__half *>(io_buf);
    float * Y_gu = reinterpret_cast<float *>(io_buf + size_t(max_chunk_sum) * size_t(h) * sizeof(__half));
    float * Y_dn = reinterpret_cast<float *>(io_buf);
    int * d_slots = d_meta, * d_offs = d_meta + k_max, * d_cnts = d_meta + 2 * k_max;
    const void ** dA = d_ptrs, ** dB = d_ptrs + k_max;
    void ** dC = const_cast<void **>(d_ptrs + 2 * k_max);
    const float alpha = 1.f, beta = 0.f;

    for (size_t c0 = 0; c0 < act.size(); c0 += B) {
        cudaEventSynchronize(pin_done);
        const int k = int(std::min<size_t>(B, act.size() - c0));
        int off = 0, max_c = 0;
        int * h_slots = pin.meta, * h_offs = pin.meta + k_max, * h_cnts = pin.meta + 2 * k_max;
        const void ** hA = const_cast<const void **>(pin.ptrs), ** hB = const_cast<const void **>(pin.ptrs + k_max);
        void ** hC = pin.ptrs + 2 * k_max;
        for (int i = 0; i < k; ++i) {
            const int sl = act[c0 + size_t(i)];
            const int c = counts_host[sl];
            h_slots[i] = sl; h_offs[i] = off; h_cnts[i] = c;
            off += c; max_c = std::max(max_c, c);
            hA[i] = W_buf + int64_t(i) * 2 * ff * h;
            hB[i] = X_g + int64_t(h_offs[i]) * h;
            hC[i] = Y_gu + int64_t(h_offs[i]) * 2 * ff;
        }
        cudaMemcpyAsync(d_meta, pin.meta, size_t(3 * k_max) * sizeof(int), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(d_ptrs, pin.ptrs, size_t(3 * k_max) * sizeof(void *), cudaMemcpyHostToDevice, s);
        cudaEventRecord(pin_done, s);

        auto dq = [&](Trellis t, const void * w, const __half * sc, int rpe, int cols, int stride, int roff) {
            auto call_dq = call(TrellisOp::DequantRot, t, w, sc, nullptr, W_buf, rpe, cols, s);
            call_dq.experts = k; call_dq.d_slots = d_slots; call_dq.out_stride_rows = stride; call_dq.out_row_off = roff;
            run(call_dq);
        };
        dq(cg, wg, scg, ff, h, 2 * ff, 0);
        dq(cu, wu, scu, ff, h, 2 * ff, ff);
        fnt_gather_x_rot_k<<<dim3(unsigned(max_c), unsigned(k)), 128, 0, s>>>(xr, groups_dev, cap, topk, d_slots, d_offs, d_cnts, X_g, h);
        for (int i = 0; i < k; ++i) {
            cublasStatus_t st1 = cublasGemmBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, 2 * ff, h_cnts[i], h, &alpha,
                                dA + i, CUDA_R_16F, h, dB + i, CUDA_R_16F, h, &beta,
                                dC + i, CUDA_R_32F, 2 * ff, 1,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st1 != CUBLAS_STATUS_SUCCESS) std::fprintf(stderr, "CUBLAS GU ERR %d\n", int(st1));
        }

        const int sw_thr = std::min(256, std::max(32, (ff / 128) * 32));
        fnt_swiglu_rot128_k<<<dim3(unsigned(max_c), unsigned(k)), unsigned(sw_thr), 0, s>>>(Y_gu, d_offs, d_cnts, X_dn, ff);
        dq(cd, wd, scd, h, ff, h, 0);

        cudaEventSynchronize(pin_done);
        for (int i = 0; i < k; ++i) {
            hA[i] = W_buf + int64_t(i) * h * ff;
            hB[i] = X_dn + int64_t(h_offs[i]) * ff;
            hC[i] = Y_dn + int64_t(h_offs[i]) * h;
        }
        cudaMemcpyAsync(d_ptrs, pin.ptrs, size_t(3 * k_max) * sizeof(void *), cudaMemcpyHostToDevice, s);
        cudaEventRecord(pin_done, s);
        for (int i = 0; i < k; ++i) {
            cublasStatus_t st2 = cublasGemmBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, h, h_cnts[i], ff, &alpha,
                                dA + i, CUDA_R_16F, ff, dB + i, CUDA_R_16F, ff, &beta,
                                dC + i, CUDA_R_32F, h, 1,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st2 != CUBLAS_STATUS_SUCCESS) std::fprintf(stderr, "CUBLAS DN ERR %d\n", int(st2));
        }
        fnt_scatter_bf16_k<<<dim3(unsigned(max_c), unsigned(k)), 256, 0, s>>>(Y_dn, groups_dev, cap, d_slots, d_offs, d_cnts, ed, h);
    }
    cudaEventSynchronize(pin_done);
    cudaFreeAsync(W_buf, s);
    cudaFreeAsync(X_dn, s);
    cudaFreeAsync(io_buf, s);
    cudaFreeAsync(d_meta, s);
    cudaFreeAsync(d_ptrs, s);

    return true;
}
}  // namespace tqllm_cuda
