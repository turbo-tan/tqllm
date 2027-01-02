#include "fitq2_kernels.cuh"

#include <stdexcept>

namespace tqllm::fitq {
namespace {

__device__ __forceinline__ uint4 v2_load_u4(const void * base, size_t byte_off, bool vec16) {
    const auto * p = static_cast<const char *>(base) + byte_off;
    if (vec16) return __ldg(reinterpret_cast<const uint4 *>(p));
    const auto * w = reinterpret_cast<const uint32_t *>(p);
    return make_uint4(__ldg(w), __ldg(w + 1), __ldg(w + 2), __ldg(w + 3));
}

// Coalesced Block-128 plain8 dp4a GEMV for small batches (1..8 tokens; pre-SM80 / TQLLM_SM70_EMULATE fallback).
// Per FORMAT.md s4 runtime latitude, both rot_in=128 and rot_in=1 plain8 matrices execute with Block-128
// dynamic A8 activations (matching CPU fitq2_a8_block128_matvec) to preserve a single shared A8 contract.
// 1 warp per output row reads 512 contiguous bytes per iteration (uint4 x 32 lanes = 4 Block-128s);
// every 8 lanes reduce one 128-block, fold with pre-divided act.amax, and finish with a 4-way tree sum
// that is bit-identical across tokens 1..8.
template<int MaxTok, bool FusedNoRotOut>
__global__ void __launch_bounds__(128) fitq2_p8_gemv_k(
    V2DenseSlices slices, int rows, int cols, A8Act act, int tokens,
    float * __restrict__ accum, void * __restrict__ out, A8OutMode mode) {
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int row = int(blockIdx.x) * 4 + warp;
    if (row >= rows) return;
    const int groups = slices.groups;
    const int grp = int(blockIdx.y);

    const int nb = cols >> 7;
    const int blk_in_iter = lane >> 3;
    const int vec_in_blk = lane & 7;
    const auto * w_row = static_cast<const char *>(slices.p.ptr[grp]) + size_t(row) * size_t(cols);
    const bool w_vec16 = (reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u;
    const bool x_vec16 = (reinterpret_cast<uintptr_t>(act.q) & 15u) == 0u;
    const int act_base = grp * tokens;

    float acc[MaxTok];
    #pragma unroll
    for (int t = 0; t < MaxTok; ++t) acc[t] = 0.f;

    for (int blk0 = 0; blk0 < nb; blk0 += 4) {
        const int blk = blk0 + blk_in_iter;
        const bool blk_ok = blk < nb;
        int d[MaxTok];
        #pragma unroll
        for (int t = 0; t < MaxTok; ++t) d[t] = 0;
        if (blk_ok) {
            const size_t off = (size_t(blk) << 7) + (size_t(vec_in_blk) << 4);
            const uint4 wv = v2_load_u4(w_row, off, w_vec16);
            const uint32_t w0 = wv.x ^ 0x80808080u;
            const uint32_t w1 = wv.y ^ 0x80808080u;
            const uint32_t w2 = wv.z ^ 0x80808080u;
            const uint32_t w3 = wv.w ^ 0x80808080u;
            #pragma unroll
            for (int t = 0; t < MaxTok; ++t) {
                if (MaxTok == 1 || t < tokens) {
                    const uint4 xv = v2_load_u4(act.q, size_t(act_base + t) * size_t(cols) + off, x_vec16);
                    int s = __dp4a(int(w0), int(xv.x), 0);
                    s = __dp4a(int(w1), int(xv.y), s);
                    s = __dp4a(int(w2), int(xv.z), s);
                    d[t] = __dp4a(int(w3), int(xv.w), s);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < MaxTok; ++t) {
            if (MaxTok == 1 || t < tokens) {
                d[t] += __shfl_xor_sync(0xffffffffu, d[t], 1);
                d[t] += __shfl_xor_sync(0xffffffffu, d[t], 2);
                d[t] += __shfl_xor_sync(0xffffffffu, d[t], 4);
                if (blk_ok && vec_in_blk == 0) {
                    const float step = __ldg(act.amax + size_t(act_base + t) * size_t(nb) + size_t(blk));
                    acc[t] = __fadd_rn(acc[t], __fmul_rn(float(d[t]), step));
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MaxTok; ++t) {
        if (MaxTok == 1 || t < tokens) {
            acc[t] = __fadd_rn(acc[t], __shfl_xor_sync(0xffffffffu, acc[t], 8));
            acc[t] = __fadd_rn(acc[t], __shfl_xor_sync(0xffffffffu, acc[t], 16));
        }
    }

    if (lane == 0) {
        if constexpr (FusedNoRotOut) {
            const auto & h = *static_cast<const FitqSlot *>(slices.meta.ptr[grp]);
            const float scale = __fmul_rn(h.unit, __ldg(static_cast<const float *>(slices.aux.ptr[grp]) + row));
            #pragma unroll
            for (int t = 0; t < MaxTok; ++t) {
                if (MaxTok == 1 || t < tokens) {
                    store_out(out, (size_t(t) * size_t(groups) + size_t(grp)) * size_t(rows) + size_t(row),
                              __fmul_rn(acc[t], scale), mode);
                }
            }
        } else {
            #pragma unroll
            for (int t = 0; t < MaxTok; ++t) {
                if (MaxTok == 1 || t < tokens) {
                    accum[(size_t(grp) * size_t(tokens) + size_t(t)) * size_t(rows) + size_t(row)] = acc[t];
                }
            }
        }
    }
}

template<bool FusedNoRotOut>
void launch_v2_p8_gemv(const V2DenseSlices & slices, int rows, int cols, A8Act act, int tokens,
                       float * accum, void * out, A8OutMode mode, cudaStream_t s) {
    const dim3 grid((rows + 3) / 4, slices.groups, 1);
    if (tokens == 1)
        fitq2_p8_gemv_k<1, FusedNoRotOut><<<grid, 128, 0, s>>>(slices, rows, cols, act, tokens, accum, out, mode);
    else if (tokens <= 4)
        fitq2_p8_gemv_k<4, FusedNoRotOut><<<grid, 128, 0, s>>>(slices, rows, cols, act, tokens, accum, out, mode);
    else
        fitq2_p8_gemv_k<8, FusedNoRotOut><<<grid, 128, 0, s>>>(slices, rows, cols, act, tokens, accum, out, mode);
}

// SM80+ Block-128 plain8 INT8 Tensor Core MMA kernel for small batches (1..8 tokens).
// 256 threads = 1 row-tile (16 output rows) x 8 K-warps per CTA (3 CTAs/SM, 32 KiB static SMEM, <= 64 regs).
// Each K-warp double-buffers whole 128-byte blocks (16 rows x 128 B = 2 KiB/stage) via 16B cp.async.cg into
// XOR-swizzled per-warp SMEM (full 128B cache-line coalescing, 0% bank conflicts), loads 16x32 A-fragments with
// ldmatrix.x4, and runs 4x mma.sync.m16n8k32.s8 across all 1..8 tokens simultaneously.
// Reduction sums 8 fixed modulo-8 K-warp streams (0-ULP bit-identical across tokens 1..8, fused rot_out=1 vs
// unfused+epilogue, grouped vs single-slice calls, and 16B vs 4B weight alignment).
template<bool FusedNoRotOut>
__global__ void __launch_bounds__(256, 3) fitq2_p8_mma8_k(
    V2DenseSlices slices, int rows, int cols, A8Act act, int tokens,
    float * __restrict__ accum, void * __restrict__ out, A8OutMode mode) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800 || TQLLM_SM70_PATH
    (void)slices; (void)rows; (void)cols; (void)act; (void)tokens; (void)accum; (void)out; (void)mode;
    tqllm_dev::sm70::no_tensor_mma();
#else
    constexpr int kKWarps = 8;
    union WarpSlot {
        __align__(16) uint4 w[2][16][8];
        float lanes[32][4];
        float out[8][20];  // stride 20 -> (2*t*20 + g) % 32 = 8*t + g: 0 bank conflicts on fused transpose
    };
    __shared__ WarpSlot smem[kKWarps];

    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t kp = uint32_t(threadIdx.x) >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;

    const int groups = slices.groups;
    const int grp = int(blockIdx.y);
    const int row0 = int(blockIdx.x * 16u);
    const int act_base = grp * tokens;
    const int nb = cols >> 7;

    const int col_e = int(2u * t);
    const bool tok_e_ok = col_e < tokens;
    const bool tok_o_ok = (col_e + 1) < tokens;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (int(kp) < nb) {
        const int words = cols >> 2;
        const void * w_ptr = slices.p.ptr[grp];
        const bool w_vec16 = (reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u;
        const auto * x_base = reinterpret_cast<const uint32_t *>(act.q);
        const uint32_t * x_row = (int(g) < tokens) ? (x_base + size_t(act_base + int(g)) * size_t(words) + t) : nullptr;
        const size_t stride_u4 = size_t(nb) << 3;
        const size_t row4_stride_u4 = stride_u4 << 2;
        const uint32_t r4 = lane >> 3;
        const uint32_t v = lane & 7u;
        const uint32_t ld_row = lane & 15u;
        const uint32_t ld_half = lane >> 4;
        const size_t base_u4 = size_t(row0 + int(r4)) * stride_u4 + v;

        auto stage_block = [&](int st, int blk) {
            const size_t g0_u4 = base_u4 + (size_t(blk) << 3);
            if (w_vec16) {
                const auto * w_u4 = static_cast<const uint4 *>(w_ptr) + g0_u4;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t r = uint32_t(q * 4) + r4;
                    tqllm_dev::cp_async_cg16(&smem[kp].w[st][r][v ^ (r & 7u)],
                                             w_u4 + size_t(q) * row4_stride_u4, 16);
                }
                tqllm_dev::cp_async_commit();
            } else {
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t r = uint32_t(q * 4) + r4;
                    smem[kp].w[st][r][v ^ (r & 7u)] =
                        v2_load_u4(w_ptr, (g0_u4 + size_t(q) * row4_stride_u4) << 4, false);
                }
            }
        };

        stage_block(0, int(kp));
        for (int b = int(kp), st = 0; b < nb; b += kKWarps, st ^= 1) {
            if (w_vec16) tqllm_dev::cp_async_wait<0>();
            __syncwarp();
            if (b + kKWarps < nb) stage_block(st ^ 1, b + kKWarps);

            int dot[4] = {0, 0, 0, 0};
            const uint32_t * xb = x_row ? (x_row + (size_t(b) << 5)) : nullptr;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t a[4];
                const uint32_t v_sw = (uint32_t(s << 1) | ld_half) ^ (ld_row & 7u);
                tqllm_dev::ldsm_x4(a, &smem[kp].w[st][ld_row][v_sw]);
                const uint32_t b0_w = xb ? __ldg(xb + size_t(s << 3)) : 0u;
                const uint32_t b1_w = xb ? __ldg(xb + size_t(s << 3) + 4u) : 0u;
                fitq_mma_s8(dot, a[0] ^ 0x80808080u, a[1] ^ 0x80808080u,
                            a[2] ^ 0x80808080u, a[3] ^ 0x80808080u, b0_w, b1_w);
            }
            if (tok_e_ok)
                v2_fold_block128_pair<false>(acc[0], acc[2], dot[0], dot[2], 0.f, act,
                                             size_t(act_base + col_e) * size_t(nb) + size_t(b));
            if (tok_o_ok)
                v2_fold_block128_pair<false>(acc[1], acc[3], dot[1], dot[3], 0.f, act,
                                             size_t(act_base + col_e + 1) * size_t(nb) + size_t(b));
        }
    }

    // Each warp exclusively owns smem[kp], so warps 1..7 reuse smem[kp].lanes directly after their loop.
    if (kp != 0u) {
        __syncwarp();
        #pragma unroll
        for (int i = 0; i < 4; ++i) smem[kp].lanes[lane][i] = acc[i];
    }
    __syncthreads();

    if (kp == 0u) {
        #pragma unroll
        for (int q = 1; q < kKWarps; ++q) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = __fadd_rn(acc[i], smem[q].lanes[lane][i]);
        }
        const int row = row0 + int(g);
        if constexpr (FusedNoRotOut) {
            const auto & h = *static_cast<const FitqSlot *>(slices.meta.ptr[grp]);
            const auto * sc = static_cast<const float *>(slices.aux.ptr[grp]);
            const float s0 = __fmul_rn(h.unit, __ldg(sc + row));
            const float s1 = __fmul_rn(h.unit, __ldg(sc + row + 8));
            if (tok_e_ok) {
                smem[0].out[col_e][g] = __fmul_rn(acc[0], s0);
                smem[0].out[col_e][g + 8u] = __fmul_rn(acc[2], s1);
            }
            if (tok_o_ok) {
                smem[0].out[col_e + 1][g] = __fmul_rn(acc[1], s0);
                smem[0].out[col_e + 1][g + 8u] = __fmul_rn(acc[3], s1);
            }
        } else {
            auto * dst = accum + size_t(act_base) * size_t(rows);
            if (tok_e_ok) {
                dst[size_t(col_e) * size_t(rows) + size_t(row)] = acc[0];
                dst[size_t(col_e) * size_t(rows) + size_t(row + 8)] = acc[2];
            }
            if (tok_o_ok) {
                dst[size_t(col_e + 1) * size_t(rows) + size_t(row)] = acc[1];
                dst[size_t(col_e + 1) * size_t(rows) + size_t(row + 8)] = acc[3];
            }
        }
    }
    if constexpr (FusedNoRotOut) {
        __syncthreads();
        if (lane < 16u && int(kp) < tokens) {
            store_out(out, (size_t(kp) * size_t(groups) + size_t(grp)) * size_t(rows) + size_t(row0 + int(lane)),
                      smem[0].out[kp][lane], mode);
        }
    }
#endif
}

bool plain8_mma8_available() {
    if (!v2_host_allow_wide128() || !tqllm::has_mma_m16n8()) return false;  // false under -DTQLLM_SM70_EMULATE
    static tqllm_dev::PerDevice avail;
    return avail.get([]() -> int64_t {
        V2RelaxedCaptureGuard relax;
        cudaFuncAttributes fa{};
        if (cudaFuncGetAttributes(&fa, reinterpret_cast<const void *>(fitq2_p8_mma8_k<false>)) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        return fa.ptxVersion >= 80 ? 1 : 0;
    }) != 0;
}

template<bool FusedNoRotOut>
void launch_v2_p8_mma8(const V2DenseSlices & slices, int rows, int cols, A8Act act, int tokens,
                       float * accum, void * out, A8OutMode mode, cudaStream_t s) {
    const dim3 grid(rows >> 4, slices.groups, 1);
    static tqllm_dev::PerDevice l1;
    v2_prefer_l1_once(l1, reinterpret_cast<const void *>(fitq2_p8_mma8_k<FusedNoRotOut>), 256);
    fitq2_p8_mma8_k<FusedNoRotOut><<<grid, 256, 0, s>>>(slices, rows, cols, act, tokens, accum, out, mode);
}

// Fused prefill Block-128 plain8 MMA + epilogue kernel (32 tokens x 128 output rows).
__global__ void __launch_bounds__(256, 4) fitq2_p8_mma32_fused_k(
    Mat m, A8Act act, int tokens, void * __restrict__ out, A8OutMode mode) {
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const int token0 = int(blockIdx.x) * kV2PrefillCols;
    const int block_row0 = int(blockIdx.y) * kV2PrefillRows;
    const int tok_count = min(kV2PrefillCols, tokens - token0);
    const int nb = m.cols >> 7;
    const int words = m.cols >> 2;
    const int rb = block_row0 + int(warp) * 16;
    const auto * w_base = static_cast<const uint32_t *>(m.p);
    const uint32_t * w_lo = w_base + size_t(rb + int(g)) * size_t(words) + t;
    const uint32_t * w_hi = w_base + size_t(rb + int(g) + 8) * size_t(words) + t;
    const auto * x_base = reinterpret_cast<const uint32_t *>(act.q);
    const bool q_aligned16 = (reinterpret_cast<uintptr_t>(act.q) & 15u) == 0u;
    const V2OffsetRowMap row_map{token0};

    __shared__ V2PrefillSmem smem;
    v2_stage_prefill32_block(act, x_base, q_aligned16, words, nb, row_map, tok_count, warp, lane, 0, smem.stage[0], false);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !TQLLM_SM70_PATH
    tqllm_dev::cp_async_wait<0>();
#endif
    __syncthreads();

    float acc[kV2PrefillCols / 8][4] = {};
    for (int b = 0; b < nb; ++b) {
        const V2PrefillActStage & cur = smem.stage[b & 1];
        if (b + 1 < nb) {
            v2_stage_prefill32_block(
                act, x_base, q_aligned16, words, nb, row_map, tok_count, warp, lane, b + 1, smem.stage[(b + 1) & 1], false);
        }

        int dot[kV2PrefillCols / 8][4] = {};
        const size_t b_w = size_t(b << 5);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const size_t sw = b_w + size_t(s << 3);
            const uint32_t a0 = __ldg(w_lo + sw) ^ 0x80808080u;
            const uint32_t a1 = __ldg(w_hi + sw) ^ 0x80808080u;
            const uint32_t a2 = __ldg(w_lo + sw + 4u) ^ 0x80808080u;
            const uint32_t a3 = __ldg(w_hi + sw + 4u) ^ 0x80808080u;
            v2_mma32_dot_step(cur, tok_count, g, t, s, a0, a1, a2, a3, dot);
        }
        v2_mma32_fold_block<false>(cur, tok_count, t, 0.f, dot, acc);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !TQLLM_SM70_PATH
        if (b + 1 < nb) tqllm_dev::cp_async_wait<0>();
#endif
        __syncthreads();
    }

    v2_transpose_acc32_to_smem(acc, tok_count, warp, lane, smem);
    v2_dense_epilogue32(m, token0, block_row0, tok_count, warp, lane, smem, out, mode);
}

// Wide 2-stage pipelined 128-column x 128-row prefill Block-128 plain8 MMA + epilogue kernel (sm_80+).
__global__ void __launch_bounds__(512, 1) fitq2_p8_mma128_fused_k(
    Mat m, A8Act act, int tokens, void * __restrict__ out, A8OutMode mode) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800 || TQLLM_SM70_PATH
    (void)m; (void)act; (void)tokens; (void)out; (void)mode;
    tqllm_dev::sm70::no_tensor_mma();
#else
    extern __shared__ __align__(16) char dyn_smem[];
    auto & smem = *reinterpret_cast<V2Prefill128Smem *>(dyn_smem);
    const uint32_t lane = uint32_t(threadIdx.x) & 31u;
    const uint32_t warp = uint32_t(threadIdx.x) >> 5;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const int token0 = int(blockIdx.x) * kV2Prefill128Cols;
    const int block_row0 = int(blockIdx.y) * kV2PrefillRows;
    const int tok_count = min(kV2Prefill128Cols, tokens - token0);
    const int nb = m.cols >> 7;
    const int words = m.cols >> 2;
    const uint32_t dec_rt = warp >> 1;
    const uint32_t dec_half = warp & 1u;
    const uint32_t rt0 = (warp >> 2) << 1;
    const int col_base = int(warp & 3u) << 5;
    const auto * w_base = static_cast<const uint32_t *>(m.p);
    const int r_lo = block_row0 + int(dec_rt) * 16 + int(g);
    const uint32_t * w_lo = w_base + size_t(r_lo) * size_t(words) + (dec_half << 2) + t;
    const uint32_t * w_hi = w_base + size_t(r_lo + 8) * size_t(words) + (dec_half << 2) + t;
    const auto * x_base = reinterpret_cast<const uint32_t *>(act.q);
    const bool q_aligned16 = (reinterpret_cast<uintptr_t>(act.q) & 15u) == 0u;
    const V2OffsetRowMap row_map{token0};

    const uint32_t ld_r = lane & 7u;
    const uint32_t ld_h = (lane >> 3) & 1u;
    const uint32_t ld_col_off = uint32_t(col_base + int((lane >> 4) << 3) + int(ld_r)) << 5;

    v2_stage_prefill128_block(act, x_base, q_aligned16, words, nb, row_map, tok_count, warp, lane, 0, smem.pipe.act[0], false);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t sw = size_t(s << 3);
        smem.pipe.w[0][s][dec_rt][dec_half][lane] =
            make_uint2(__ldg(w_lo + sw) ^ 0x80808080u, __ldg(w_hi + sw) ^ 0x80808080u);
    }
    tqllm_dev::cp_async_wait<0>();
    __syncthreads();

    float acc[2][4][4] = {};
    for (int b = 0; b < nb; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (b + 1) < nb;

        uint2 nw[4];
        if (has_next) {
            v2_stage_prefill128_block(
                act, x_base, q_aligned16, words, nb, row_map, tok_count, warp, lane, b + 1, smem.pipe.act[nxt], false);
            const size_t b_w = size_t((b + 1) << 5);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const size_t sw = b_w + size_t(s << 3);
                nw[s] = make_uint2(__ldg(w_lo + sw) ^ 0x80808080u, __ldg(w_hi + sw) ^ 0x80808080u);
            }
        }

        const uint32_t * ld_base = smem.pipe.act[cur].q + ld_col_off;
        int dot[2][4][4] = {};
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (col_base < tok_count) v2_mma128_dot_step(smem.pipe, cur, rt0, lane, ld_base, ld_r, ld_h, s, dot);
            if (has_next) smem.pipe.w[nxt][s][dec_rt][dec_half][lane] = nw[s];
        }
        if (col_base < tok_count) v2_mma128_fold_block<false>(smem.pipe.act[cur], col_base, t, 0.f, dot, acc);
        if (has_next) {
            tqllm_dev::cp_async_wait<0>();
            __syncthreads();
        }
    }
    __syncthreads();

    const auto & h = *static_cast<const FitqSlot *>(m.meta);
    v2_epilogue128_from_acc(
        h, static_cast<const float *>(m.aux), block_row0, acc, tok_count, warp, lane, smem,
        V2DenseStore4{out, token0, m.rows, mode});
#endif
}

} // namespace

void v2_mma_plain8(const Mat & m, A8Act act, int tokens, int tile, int splits, float * accum,
                   void * out, A8OutMode mode, cudaStream_t s,
                   const V2DenseSlices * slices) {
    if (tokens <= 0) return;
    if (!fitq2_rows_ok(m.rows, true, (m.layout >> 8) != 0u || tile != 8) || m.cols <= 0 || (m.cols & 127) != 0)
        throw std::invalid_argument("FITQ2 plain8: cols must be a multiple of 128, rows of 16 (of 128 for prefill or output rotation)");
    if (splits != 1) throw std::invalid_argument("FITQ2 plain8: splits must be 1");
    require_v2_s8("FITQ2 plain8");
    if (tile == 8) {
        if (tokens > 8) throw std::invalid_argument("FITQ2 plain8: tile=8 requires tokens <= 8");
        const bool fused = ((m.layout >> 8) == 0u && !accum);
        const V2DenseSlices tbl = v2_resolve_dense_slices(m, slices, tile, tokens, fused, "FITQ2 plain8");
        const bool use_mma8 = plain8_mma8_available();
        if (fused) {
            if (!out) throw std::invalid_argument("FITQ2 plain8: fused out must be non-null");
            if (use_mma8) launch_v2_p8_mma8<true>(tbl, m.rows, m.cols, act, tokens, nullptr, out, mode, s);
            else launch_v2_p8_gemv<true>(tbl, m.rows, m.cols, act, tokens, nullptr, out, mode, s);
        } else {
            if (!accum) throw std::invalid_argument("FITQ2 plain8: accum must be non-null");
            if (use_mma8) launch_v2_p8_mma8<false>(tbl, m.rows, m.cols, act, tokens, accum, nullptr, mode, s);
            else launch_v2_p8_gemv<false>(tbl, m.rows, m.cols, act, tokens, accum, nullptr, mode, s);
        }
    } else if (tile == 32) {
        if (slices) throw std::invalid_argument("FITQ2 plain8: grouped slices require tile=8");
        if (!out || !m.meta || !m.aux)
            throw std::invalid_argument("FITQ2 plain8: out/meta/aux must be non-null");
        const int gy = m.rows >> 7;
        if (gy > kMaxGridY) throw std::invalid_argument("FITQ2 plain8: row count exceeds gridDim.y");
        constexpr size_t kWideSmem = sizeof(V2Prefill128Smem);
        if (v2_host_allow_wide128() && v2_use_dense_wide128(tokens, tqllm::has_mma_m16n8()) &&
            tqllm_dev::smem_optin() >= kWideSmem) {
            static tqllm_dev::PerDevice wide_optin;
            v2_set_dyn_smem_once(wide_optin, fitq2_p8_mma128_fused_k, kWideSmem, "fitq2_p8_mma128_fused_k");
            const dim3 grid((tokens + kV2Prefill128Cols - 1) / kV2Prefill128Cols, gy, 1);
            fitq2_p8_mma128_fused_k<<<grid, 512, kWideSmem, s>>>(m, act, tokens, out, mode);
        } else {
            const dim3 grid((tokens + 31) / 32, gy, 1);
            fitq2_p8_mma32_fused_k<<<grid, 256, 0, s>>>(m, act, tokens, out, mode);
        }
    } else {
        throw std::invalid_argument("FITQ2 plain8: unsupported tile");
    }
    check_cuda(cudaGetLastError());
}

} // namespace tqllm::fitq
