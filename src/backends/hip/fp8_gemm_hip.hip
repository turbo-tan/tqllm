// Native AMD RDNA4 (gfx12xx) wave32 FP8 WMMA implementation of tqllm_cuda::Fp8Gemm for MXFP8 prefill GEMMs.
// Supports both direct packed MXFP8 weights [rows, k + k/32] (zero FP16 dequant) and FP16-quantized weights
// cached in compact row-major E4M3 + plain UE8M0 buffers, outputting F32, FP16, or BF16 without cuBLASLt/hipBLASLt.
// On RDNA3 (gfx11xx), Fp8Gemm::mxfp8_supported() returns false and callers fall back to dequant_h + hipBLASLt FP16.
#include "dev_alloc.cuh"
#include "fp8_gemm.cuh"
#include "hip_caps_rules.hpp"
#include "hip_wmma.cuh"
#include "mxfp8_hip.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace tqllm_cuda {
namespace {

using tqllm_hip::e8m0_to_f32;
using tqllm_hip::wmma::F32Acc;
using tqllm_hip::wmma::Fp8Frag;
using tqllm_hip::wmma::mma_fp8;

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("fp8 gemm: ") + what + ": " + cudaGetErrorString(e));
}

[[noreturn]] void fp8_hip_unsupported(const char * what) {
    throw std::runtime_error(std::string(what) + ": not supported on the HIP backend yet");
}

// Fail-closed capture query: returns true if capturing or if the query fails.
bool is_stream_capturing(cudaStream_t s, const char * what) {
    const hipStream_t hs = tqllm_hip_shim::normalize_stream(s);
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    const hipError_t e = hipStreamIsCapturing(hs, &st);
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("fp8 gemm: ") + what + " capture query failed: " + hipGetErrorString(e));
    }
    return st != hipStreamCaptureStatusNone;
}

void require_not_capturing(cudaStream_t s, const char * what) {
    if (is_stream_capturing(s, what)) {
        throw std::runtime_error(std::string("fp8 gemm: ") + what + " forbidden during graph capture");
    }
}

struct DevU8Guard {
    uint8_t * p = nullptr;
    DevU8Guard() = default;
    DevU8Guard(const DevU8Guard &) = delete;
    DevU8Guard & operator=(const DevU8Guard &) = delete;
    ~DevU8Guard() noexcept { if (p) (void) tqllm_cuda::dev_free(p); }
    void alloc(size_t bytes, const char * what) {
        ck(tqllm_cuda::dev_malloc(&p, bytes), what);
    }
    uint8_t * release() noexcept {
        uint8_t * out = p;
        p = nullptr;
        return out;
    }
};

void grow_u8_pair(uint8_t *& a, size_t & a_cap, size_t a_need, const char * a_tag,
                  uint8_t *& b, size_t & b_cap, size_t b_need, const char * b_tag,
                  cudaStream_t s, const char * what) {
    const bool grow_a = a_need > a_cap;
    const bool grow_b = b_need > b_cap;
    if (!grow_a && !grow_b) return;
    require_not_capturing(s, what);
    DevU8Guard next_a, next_b;
    if (grow_a) next_a.alloc(a_need, a_tag);
    if (grow_b) next_b.alloc(b_need, b_tag);
    ck(cudaDeviceSynchronize(), "grow sync");
    if (grow_a) {
        if (a) (void) tqllm_cuda::dev_free(a);
        a = next_a.release();
        a_cap = a_need;
    }
    if (grow_b) {
        if (b) (void) tqllm_cuda::dev_free(b);
        b = next_b.release();
        b_cap = b_need;
    }
}

template <class ResEntry>
void free_res_entry(ResEntry & r) noexcept {
    if (r.w8) (void) tqllm_cuda::dev_free(r.w8);
    if (r.sw) (void) tqllm_cuda::dev_free(r.sw);
    if (r.mx_sw) (void) tqllm_cuda::dev_free(r.mx_sw);
}

template <class ResMap>
void free_all_residents(ResMap & res, size_t & res_used) noexcept {
    for (auto & [k, r] : res) free_res_entry(r);
    res.clear();
    res_used = 0u;
}

void validate_mxfp8_gemm_args(bool mxfp8, const uint8_t * x8, const uint8_t * mx_sx,
                              size_t x8_cap, size_t mx_sx_cap, const void * y,
                              int rows, int k, int tok, int ldo, const char * op) {
    if (!mxfp8) throw std::logic_error(std::string("fp8 gemm: ") + op + " requires MXFP8");
    if (!x8 || !mx_sx || !y || rows <= 0 || k <= 0 || tok <= 0 || (k % 32) != 0 || ldo < rows)
        throw std::invalid_argument(std::string("fp8 gemm: invalid ") + op + " geometry");
    if (size_t(tok) * size_t(k) > x8_cap || Fp8Gemm::mxfp8_scale_bytes(tok, k) > mx_sx_cap)
        throw std::invalid_argument("fp8 gemm: activation buffer smaller than requested tokens");
}

__global__ void fill_float_k(float * __restrict__ dst, int n, float v) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < n) dst[i] = v;
}

// Quantize row-major FP16 [rows, cols] (stride ld_in, cols % 32 == 0) into row-major E4M3 + plain UE8M0 scales.
// 8 threads per 32-element block (4 elements/thread), 1 warp per row (4 k-blocks/warp), 8 rows per 256-thread CTA.
template <bool Vec4>
__global__ void __launch_bounds__(256) quant_mxfp8_rows_k(
    const __half * __restrict__ in, int r0, int rows, int cols, int ld_in,
    uint8_t * __restrict__ out, uint8_t * __restrict__ sc
) {
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int r = r0 + int(blockIdx.x) * 8 + warp;
    const int kb = int(blockIdx.y) * 4 + (lane >> 3);
    const int lane8 = lane & 7;
    const int k_blocks = cols >> 5;
    if (r >= rows || kb >= k_blocks) return;

    const __half * src = in + size_t(r) * size_t(ld_in) + size_t(kb) * 32u + size_t(lane8 << 2);
    float v0, v1, v2, v3;
    if constexpr (Vec4) {
        const float4 f = tqllm_hip::load_f16_4(src);
        v0 = f.x; v1 = f.y; v2 = f.z; v3 = f.w;
    } else {
        v0 = __half2float(src[0]);
        v1 = __half2float(src[1]);
        v2 = __half2float(src[2]);
        v3 = __half2float(src[3]);
    }
    tqllm_hip::mxfp8_quant_vec4_store(v0, v1, v2, v3, r, kb, cols, lane8, out, sc);
}

void launch_quant_mxfp8_rows(const __half * in, int rows, int cols, int ld_in,
                             uint8_t * out, uint8_t * sc, cudaStream_t s, const char * tag) {
    if (!in || !out || !sc || rows <= 0 || cols <= 0 || (cols % 32) != 0 || ld_in < cols)
        throw std::invalid_argument(std::string("fp8 gemm: invalid ") + tag + " geometry");
    const unsigned gy = unsigned(((cols / 32) + 3) / 4);
    if (gy > 65535u) throw std::invalid_argument(std::string("fp8 gemm: k exceeds ") + tag + " grid limit");
    const bool vec4 = ((reinterpret_cast<uintptr_t>(in) & 7u) == 0u) && ((ld_in & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(out) & 3u) == 0u);
    constexpr int kMaxRowsChunk = 65535 * 8;
    for (int r0 = 0; r0 < rows; ) {
        const int nr = std::min(kMaxRowsChunk, rows - r0);
        const unsigned gx = unsigned((nr + 7) / 8);
        if (vec4) {
            quant_mxfp8_rows_k<true><<<dim3{gx, gy, 1u}, 256, 0, s>>>(in, r0, rows, cols, ld_in, out, sc);
        } else {
            quant_mxfp8_rows_k<false><<<dim3{gx, gy, 1u}, 256, 0, s>>>(in, r0, rows, cols, ld_in, out, sc);
        }
        tqllm_hip::check_launch(tag);
        r0 += nr;
    }
}

template <class OutT>
__device__ __forceinline__ OutT convert_mxfp8_out(float v) {
    if constexpr (std::is_same_v<OutT, float>) return v;
    else if constexpr (std::is_same_v<OutT, __half>) return __float2half_rn(v);
    else return __float2bfloat16_rn(v);
}

// Native RDNA4 (gfx12xx) wave32 FP8 WMMA GEMM.
// Computes Y[n * ldy + m] = sum_k dequant(W[m, k]) * dequant(x8[n, k], sx[n, k/32]) with FP32 accumulation.
// PACKED = true reads packed MXFP8 weights [M, K + K/32] (sw ignored); PACKED = false reads separate w8 [M, K] + sw [M, K/32].
// LDS_STRIDE = BK + 16 eliminates LDS bank conflicts and enables ds_load_2addr_b64.
// ALIGN16 = true uses BK = 64 (16B vector loads + 2-byte scale loads); ALIGN16 = false uses BK = 32 fallback.
template <int W_M, int W_N, int WN_TILES, bool DOUBLE_BUF, bool ALIGN16, bool PACKED, class OutT>
__global__ void __launch_bounds__(W_M * W_N * 32) mxfp8_wmma_k(
    const uint8_t * __restrict__ w_data,
    const uint8_t * __restrict__ sw,
    const uint8_t * __restrict__ x8,
    const uint8_t * __restrict__ sx,
    OutT * __restrict__ y,
    int M, int N, int K, int ldy
) {
#if defined(__GFX12__)
    static_assert((WN_TILES & 1) == 0);
    constexpr int WM_TILES = 2;
    constexpr int BK = ALIGN16 ? 64 : 32;
    constexpr int BM = W_M * WM_TILES * 16;
    constexpr int BN = W_N * WN_TILES * 16;
    constexpr int NTHREADS = W_M * W_N * 32;
    constexpr int KB_STEP = BK / 32;
    constexpr int LDS_STRIDE = BK + 16;
    constexpr int K_CHUNKS = BK / 16;
    constexpr int A_ITERS = (BM * K_CHUNKS) / NTHREADS;
    constexpr int B_ITERS = (BN * K_CHUNKS) / NTHREADS;
    static_assert((BM * K_CHUNKS) % NTHREADS == 0 && A_ITERS >= 1);
    static_assert((BN * K_CHUNKS) % NTHREADS == 0 && B_ITERS >= 1);
    static_assert(BM <= NTHREADS && BN <= NTHREADS);
    constexpr int ROW_STEP = NTHREADS / K_CHUNKS;
    constexpr int BUFS = DOUBLE_BUF ? 2 : 1;

    __shared__ __align__(16) uint8_t sA[BUFS][BM][LDS_STRIDE];
    __shared__ __align__(16) uint8_t sB[BUFS][BN][LDS_STRIDE];
    __shared__ __align__(16) float sSA[BUFS][KB_STEP][BM];
    __shared__ __align__(16) float sSB[BUFS][KB_STEP][BN];

    const int num_m = int((uint64_t(M) + uint64_t(BM) - 1u) / uint64_t(BM));
    const int num_n = int((uint64_t(N) + uint64_t(BN) - 1u) / uint64_t(BN));
    const int pid = int(blockIdx.x);
    constexpr int GROUP_M = 8;
    const int group_size = GROUP_M * num_n;
    const int group_id = pid / group_size;
    const int first_m = group_id * GROUP_M;
    const int gm_size = min(num_m - first_m, GROUP_M);
    const int in_group = pid % group_size;
    const int bm = first_m + (in_group % gm_size);
    const int bn = in_group / gm_size;
    const int m0 = bm * BM;
    const int n0 = bn * BN;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm0 = (warp / W_N) * WM_TILES * 16;
    const int wn0 = (warp % W_N) * WN_TILES * 16;
    const uint32_t lane16 = uint32_t(lane) & 15u;
    const uint32_t half16 = uint32_t(lane) >> 4;
    const int k_blocks = K >> 5;
    const size_t w_stride = PACKED ? (size_t(K) + size_t(k_blocks)) : size_t(K);

    const int r0 = tid / K_CHUNKS;
    const int c16 = (tid % K_CHUNKS) * 16;
    const bool full_m = (m0 + BM <= M);
    const bool full_n = (n0 + BN <= N);

    auto load_g = [&](int k0, uint4 (&rA)[A_ITERS], uint4 (&rB)[B_ITERS], uint16_t & rSA, uint16_t & rSB) {
#pragma unroll
        for (int t = 0; t < A_ITERS; ++t) {
            const int gm = m0 + r0 + t * ROW_STEP;
            const int cm = full_m ? gm : min(gm, M - 1);
            const uint8_t * wp = w_data + size_t(cm) * w_stride + size_t(k0) + size_t(c16);
            if constexpr (ALIGN16) {
                rA[t] = *reinterpret_cast<const uint4 *>(wp);
            } else {
                std::memcpy(&rA[t], wp, sizeof(uint4));
            }
        }
#pragma unroll
        for (int t = 0; t < B_ITERS; ++t) {
            const int gn = n0 + r0 + t * ROW_STEP;
            const int cn = full_n ? gn : min(gn, N - 1);
            const uint8_t * xp = x8 + size_t(cn) * size_t(K) + size_t(k0) + size_t(c16);
            if constexpr (ALIGN16) {
                rB[t] = *reinterpret_cast<const uint4 *>(xp);
            } else {
                std::memcpy(&rB[t], xp, sizeof(uint4));
            }
        }
        const int kb0 = k0 >> 5;
        if (tid < BM) {
            const int gm = m0 + tid;
            const int cm = full_m ? gm : min(gm, M - 1);
            const uint8_t * sp = PACKED
                ? (w_data + size_t(cm) * w_stride + size_t(K) + size_t(kb0))
                : (sw + size_t(cm) * size_t(k_blocks) + size_t(kb0));
            if constexpr (ALIGN16) {
                rSA = *reinterpret_cast<const uint16_t *>(sp);
            } else {
                rSA = uint16_t(*sp);
            }
        }
        if (tid < BN) {
            const int gn = n0 + tid;
            const int cn = full_n ? gn : min(gn, N - 1);
            const uint8_t * sp = sx + size_t(cn) * size_t(k_blocks) + size_t(kb0);
            if constexpr (ALIGN16) {
                rSB = *reinterpret_cast<const uint16_t *>(sp);
            } else {
                rSB = uint16_t(*sp);
            }
        }
    };
    auto store_s = [&](int buf, const uint4 (&rA)[A_ITERS], const uint4 (&rB)[B_ITERS], uint16_t rSA, uint16_t rSB) {
#pragma unroll
        for (int t = 0; t < A_ITERS; ++t) {
            const int r = r0 + t * ROW_STEP;
            const bool ok = full_m || (m0 + r < M);
            *reinterpret_cast<uint4 *>(&sA[buf][r][c16]) = ok ? rA[t] : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int t = 0; t < B_ITERS; ++t) {
            const int r = r0 + t * ROW_STEP;
            const bool ok = full_n || (n0 + r < N);
            *reinterpret_cast<uint4 *>(&sB[buf][r][c16]) = ok ? rB[t] : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < BM) {
            const bool ok = full_m || (m0 + tid < M);
            sSA[buf][0][tid] = ok ? e8m0_to_f32(uint8_t(rSA & 255u)) : 0.0f;
            if constexpr (KB_STEP == 2) sSA[buf][1][tid] = ok ? e8m0_to_f32(uint8_t(rSA >> 8)) : 0.0f;
        }
        if (tid < BN) {
            const bool ok = full_n || (n0 + tid < N);
            sSB[buf][0][tid] = ok ? e8m0_to_f32(uint8_t(rSB & 255u)) : 0.0f;
            if constexpr (KB_STEP == 2) sSB[buf][1][tid] = ok ? e8m0_to_f32(uint8_t(rSB >> 8)) : 0.0f;
        }
    };

    F32Acc acc[WM_TILES][WN_TILES];
#pragma unroll
    for (int im = 0; im < WM_TILES; ++im) {
#pragma unroll
        for (int in = 0; in < WN_TILES; ++in) {
            acc[im][in] = tqllm_hip::wmma::zero_f32();
        }
    }

    uint4 rA[A_ITERS], rB[B_ITERS];
    uint16_t rSA = 0u, rSB = 0u;
    int buf = 0;

    if constexpr (DOUBLE_BUF) {
        load_g(0, rA, rB, rSA, rSB);
        store_s(0, rA, rB, rSA, rSB);
        __syncthreads();
    }

    for (int k0 = 0; k0 < K; k0 += BK) {
        if constexpr (!DOUBLE_BUF) {
            load_g(k0, rA, rB, rSA, rSB);
            store_s(0, rA, rB, rSA, rSB);
            __syncthreads();
        } else if (k0 + BK < K) {
            load_g(k0 + BK, rA, rB, rSA, rSB);
        }

#pragma unroll
        for (int ks = 0; ks < KB_STEP; ++ks) {
            const int kk = ks * 32;
            Fp8Frag fb0[WN_TILES], fb1[WN_TILES];
            float sb[WN_TILES];
#pragma unroll
            for (int in = 0; in < WN_TILES; ++in) {
                const int br = wn0 + in * 16 + int(lane16);
                const uint2 v0 = *reinterpret_cast<const uint2 *>(&sB[buf][br][kk + int(half16 * 8u)]);
                const uint2 v1 = *reinterpret_cast<const uint2 *>(&sB[buf][br][kk + 16 + int(half16 * 8u)]);
                fb0[in] = Fp8Frag{int(v0.x), int(v0.y)};
                fb1[in] = Fp8Frag{int(v1.x), int(v1.y)};
                sb[in] = sSB[buf][ks][br];
            }
#pragma unroll
            for (int im = 0; im < WM_TILES; ++im) {
                const int ar = wm0 + im * 16 + int(lane16);
                const uint2 v0 = *reinterpret_cast<const uint2 *>(&sA[buf][ar][kk + int(half16 * 8u)]);
                const uint2 v1 = *reinterpret_cast<const uint2 *>(&sA[buf][ar][kk + 16 + int(half16 * 8u)]);
                const Fp8Frag fa0 = Fp8Frag{int(v0.x), int(v0.y)};
                const Fp8Frag fa1 = Fp8Frag{int(v1.x), int(v1.y)};
                const float4 s0 = *reinterpret_cast<const float4 *>(&sSA[buf][ks][wm0 + im * 16 + int(half16 * 8u)]);
                const float4 s1 = *reinterpret_cast<const float4 *>(&sSA[buf][ks][wm0 + im * 16 + int(half16 * 8u) + 4]);
                const float swv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
                for (int in0 = 0; in0 < WN_TILES; in0 += 2) {
                    F32Acc t0 = mma_fp8(fa0, fb0[in0], tqllm_hip::wmma::zero_f32());
                    F32Acc t1 = mma_fp8(fa0, fb0[in0 + 1], tqllm_hip::wmma::zero_f32());
                    t0 = mma_fp8(fa1, fb1[in0], t0);
                    t1 = mma_fp8(fa1, fb1[in0 + 1], t1);
                    const float sb0 = sb[in0], sb1 = sb[in0 + 1];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[im][in0][i]     = fmaf(t0[i] * sb0, swv[i], acc[im][in0][i]);
                        acc[im][in0 + 1][i] = fmaf(t1[i] * sb1, swv[i], acc[im][in0 + 1][i]);
                    }
                }
            }
        }
        if constexpr (!DOUBLE_BUF) {
            __syncthreads();
        } else if (k0 + BK < K) {
            buf ^= 1;
            store_s(buf, rA, rB, rSA, rSB);
            __syncthreads();
        }
    }

#pragma unroll
    for (int im = 0; im < WM_TILES; ++im) {
#pragma unroll
        for (int in = 0; in < WN_TILES; ++in) {
            const int gn = n0 + wn0 + in * 16 + int(lane16);
            if (gn < N) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int gm = m0 + wm0 + im * 16 + int(half16 * 8u) + i;
                    if (gm < M) y[size_t(gn) * size_t(ldy) + size_t(gm)] = convert_mxfp8_out<OutT>(acc[im][in][i]);
                }
            }
        }
    }
#else
    (void) w_data; (void) sw; (void) x8; (void) sx; (void) y; (void) M; (void) N; (void) K; (void) ldy;
    __builtin_trap();
#endif
}

template <int BM, int BN, int NTHREADS>
unsigned checked_gemm_grid(int rows, int tok) {
    const uint64_t num_m = (uint64_t(rows) + uint64_t(BM) - 1u) / uint64_t(BM);
    const uint64_t num_n = (uint64_t(tok) + uint64_t(BN) - 1u) / uint64_t(BN);
    const uint64_t max_tiles = uint64_t(std::numeric_limits<uint32_t>::max()) / uint64_t(NTHREADS);
    if (num_m == 0u || num_n == 0u || num_m > max_tiles / num_n)
        throw std::invalid_argument("fp8 gemm: grid size overflows uint32");
    return static_cast<unsigned>(num_m * num_n);
}

template <bool PACKED, class OutT>
void launch_mxfp8_wmma(const uint8_t * w_data, const uint8_t * sw, const uint8_t * x8, const uint8_t * sx,
                       OutT * y, int rows, int k, int tok, int ldo, cudaStream_t s, const char * tag) {
    const int k_blocks = k >> 5;
    bool aligned64 = false;
    if constexpr (PACKED) {
        const size_t w_stride = size_t(k) + size_t(k_blocks);
        // Because w_stride = (k / 32) * 33 and gcd(33, 16) == 1, (w_stride & 15) == 0 implies k % 512 == 0.
        aligned64 = ((reinterpret_cast<uintptr_t>(w_data) | reinterpret_cast<uintptr_t>(x8) |
                      reinterpret_cast<uintptr_t>(sx) | w_stride) & 15u) == 0u;
    } else {
        aligned64 = ((k & 63) == 0) &&
                    (((reinterpret_cast<uintptr_t>(w_data) | reinterpret_cast<uintptr_t>(x8)) & 15u) == 0u) &&
                    (((reinterpret_cast<uintptr_t>(sw) | reinterpret_cast<uintptr_t>(sx)) & 1u) == 0u);
    }
    if (aligned64 && tok > 64) {
        const unsigned grid = checked_gemm_grid<128, 128, 256>(rows, tok);
        mxfp8_wmma_k<4, 2, 4, false, true, PACKED, OutT><<<grid, 256, 0, s>>>(
            w_data, sw, x8, sx, y, rows, tok, k, ldo);
    } else if (aligned64) {
        const unsigned grid = checked_gemm_grid<128, 32, 128>(rows, tok);
        mxfp8_wmma_k<4, 1, 2, true, true, PACKED, OutT><<<grid, 128, 0, s>>>(
            w_data, sw, x8, sx, y, rows, tok, k, ldo);
    } else {
        const unsigned grid = checked_gemm_grid<64, 64, 128>(rows, tok);
        mxfp8_wmma_k<2, 2, 2, false, false, PACKED, OutT><<<grid, 128, 0, s>>>(
            w_data, sw, x8, sx, y, rows, tok, k, ldo);
    }
    tqllm_hip::check_launch(tag);
}

size_t target_buf_bytes(size_t elems) { return std::max<size_t>(elems, 32u); }

size_t target_scale_bytes(size_t elems, int min_rows) {
    return std::max<size_t>((elems / 32u) + ((elems % 32u) != 0u), size_t(std::max(1, min_rows)));
}

}  // namespace

void fp8_quant_rows(const __half *, int, int, int, uint8_t *, float *, cudaStream_t) {
    fp8_hip_unsupported("fp8_quant_rows");
}
void fp8_scale_out(__half *, int, int, int, const float *, const float *, float, cudaStream_t) {
    fp8_hip_unsupported("fp8_scale_out");
}
void fp8_h_to_bf16_scaled(const __half *, __nv_bfloat16 *, int, int, const float *, const float *, float, cudaStream_t) {
    fp8_hip_unsupported("fp8_h_to_bf16_scaled");
}

bool Fp8Gemm::supported() { return false; }

bool Fp8Gemm::default_on() { return false; }

bool Fp8Gemm::mxfp8_supported() {
    static std::array<std::atomic<uint8_t>, 64> cache{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    const bool cacheable = (dev >= 0 && dev < int(cache.size()));
    if (cacheable) {
        const uint8_t v = cache[size_t(dev)].load(std::memory_order_relaxed);
        if (v != 0u) return v == 2u;
    }
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    const bool ok = tqllm::hip_mxfp8_wmma_supported(prop.gcnArchName, prop.warpSize);
    if (cacheable) cache[size_t(dev)].store(ok ? 2u : 1u, std::memory_order_relaxed);
    return ok;
}

size_t Fp8Gemm::mxfp8_scale_bytes(int rows, int k) {
    if (rows <= 0 || k <= 0 || (k % 32) != 0) return 0u;
    return size_t(rows) * size_t(k / 32);
}

void Fp8Gemm::init(size_t /*max_w*/, size_t max_x, int /*max_rows*/, int max_tok,
                   size_t resident_bytes, size_t /*ws_bytes*/) {
    if (!mxfp8_supported())
        throw std::runtime_error("fp8 gemm: native MXFP8 WMMA requires AMD RDNA4 (gfx12xx)");
    require_not_capturing(nullptr, "init");
    const size_t x_bytes = target_buf_bytes(max_x);
    const size_t sx_bytes = target_scale_bytes(x_bytes, max_tok);
    // Allocate activation buffers before releasing prior allocations (transactional on OOM).
    // Weight scratch (w8_ / mx_sw_) stays lazy so packed-MXFP8 callers pay zero unpack VRAM.
    DevU8Guard next_x8, next_sx;
    next_x8.alloc(x_bytes, "x8 alloc");
    next_sx.alloc(sx_bytes, "mx_sx alloc");
    if (w8_ || mx_sw_ || x8_ || mx_sx_ || !res_.empty()) ck(cudaDeviceSynchronize(), "init sync");
    free_all_residents(res_, res_used_);
    res_budget_ = resident_bytes;
    if (w8_) { (void) tqllm_cuda::dev_free(w8_); w8_ = nullptr; }
    if (mx_sw_) { (void) tqllm_cuda::dev_free(mx_sw_); mx_sw_ = nullptr; }
    if (x8_) (void) tqllm_cuda::dev_free(x8_);
    if (mx_sx_) (void) tqllm_cuda::dev_free(mx_sx_);
    x8_ = next_x8.release();
    mx_sx_ = next_sx.release();
    w8_cap_ = 0u;
    mx_sw_cap_ = 0u;
    x8_cap_ = x8_init_ = x_bytes;
    mx_sx_cap_ = mx_sx_init_ = sx_bytes;
    ws_bytes_ = 0u;
    mxfp8_ = true;
}

Fp8Gemm::~Fp8Gemm() {
    free_all_residents(res_, res_used_);
    if (mx_sw_) (void) tqllm_cuda::dev_free(mx_sw_);
    if (w8_) (void) tqllm_cuda::dev_free(w8_);
    if (mx_sx_) (void) tqllm_cuda::dev_free(mx_sx_);
    if (x8_) (void) tqllm_cuda::dev_free(x8_);
}

bool Fp8Gemm::prepare_prequant_x(int tok, int k, uint8_t ** out_x8, uint8_t ** out_sx) {
    if (!mxfp8_ || (k % 32) != 0 || tok <= 0 || k <= 0) return false;
    grow_u8_pair(x8_, x8_cap_, size_t(tok) * size_t(k), "x8 grow",
                 mx_sx_, mx_sx_cap_, mxfp8_scale_bytes(tok, k), "mx_sx grow",
                 nullptr, "prepare_prequant_x grow");
    if (out_x8) *out_x8 = x8_;
    if (out_sx) *out_sx = mx_sx_;
    return true;
}

void Fp8Gemm::ensure_mxfp8_w(const void * key, const __half * w, int rows, int k, cudaStream_t s,
                             const uint8_t *& w8_out, const uint8_t *& mx_sw_out) {
    if (rows <= 0 || k <= 0 || (k % 32) != 0)
        throw std::invalid_argument("fp8 gemm: invalid MXFP8 weight geometry");
    const size_t wbytes = size_t(rows) * size_t(k);
    const size_t sbytes = mxfp8_scale_bytes(rows, k);
    auto it = key ? res_.find(key) : res_.end();
    if (it == res_.end()) {
        if (!w) throw std::invalid_argument("fp8 gemm: weights neither resident nor given");
        if (key && res_budget_ >= wbytes + sbytes && res_used_ <= res_budget_ - (wbytes + sbytes) &&
            !is_stream_capturing(s, "ensure_mxfp8_w resident")) {
            DevU8Guard rw8, rsw;
            rw8.alloc(wbytes, "resident w8");
            rsw.alloc(sbytes, "resident mx_sw");
            launch_quant_mxfp8_rows(w, rows, k, k, rw8.p, rsw.p, s, "fp8_gemm quant_w(res)");
            try {
                it = res_.emplace(key, Resident{rw8.p, nullptr, rsw.p, wbytes + sbytes}).first;
            } catch (...) {
                // Quantization kernel may still be writing rw8/rsw asynchronously on s; synchronize before freeing.
                (void) cudaStreamSynchronize(s);
                throw;
            }
            rw8.release();
            rsw.release();
            res_used_ += wbytes + sbytes;
        }
    }
    if (it != res_.end()) {
        w8_out = it->second.w8;
        mx_sw_out = it->second.mx_sw;
        return;
    }
    grow_u8_pair(w8_, w8_cap_, wbytes, "w8 grow",
                 mx_sw_, mx_sw_cap_, sbytes, "mx_sw grow",
                 s, "ensure_mxfp8_w grow");
    launch_quant_mxfp8_rows(w, rows, k, k, w8_, mx_sw_, s, "fp8_gemm quant_w");
    w8_out = w8_;
    mx_sw_out = mx_sw_;
}

size_t Fp8Gemm::evict_res_to(size_t budget) {
    res_budget_ = budget;
    if (res_used_ <= res_budget_ || res_.empty()) return 0u;
    require_not_capturing(nullptr, "evict_res_to");
    ck(cudaDeviceSynchronize(), "evict res sync");
    size_t freed = 0u;
    for (auto it = res_.begin(); it != res_.end() && res_used_ > res_budget_;) {
        Resident & r = it->second;
        free_res_entry(r);
        res_used_ -= r.bytes;
        freed += r.bytes;
        it = res_.erase(it);
    }
    return freed;
}

bool Fp8Gemm::needs_shrink(size_t max_w, size_t max_x, int max_rows, int max_tok, size_t /*ws_bytes*/) const {
    if (!mxfp8_) return false;
    const size_t tw = target_buf_bytes(max_w);
    const size_t tsw = target_scale_bytes(tw, max_rows);
    const size_t tx = target_buf_bytes(max_x);
    const size_t tsx = target_scale_bytes(tx, max_tok);
    return (w8_ && w8_cap_ > tw) || (mx_sw_ && mx_sw_cap_ > tsw) ||
           (x8_ && (x8_cap_ > tx || x8_init_ > tx)) || (mx_sx_ && (mx_sx_cap_ > tsx || mx_sx_init_ > tsx));
}

size_t Fp8Gemm::shrink_to(size_t max_w, size_t max_x, int max_rows, int max_tok,
                          size_t resident_bytes, size_t ws_bytes) {
    size_t freed = evict_res_to(resident_bytes);
    if (!needs_shrink(max_w, max_x, max_rows, max_tok, ws_bytes)) return freed;
    require_not_capturing(nullptr, "shrink_to");
    ck(cudaDeviceSynchronize(), "shrink_to sync");
    const size_t tw = target_buf_bytes(max_w);
    const size_t tsw = target_scale_bytes(tw, max_rows);
    const size_t tx = target_buf_bytes(max_x);
    const size_t tsx = target_scale_bytes(tx, max_tok);
    auto shrink_u8 = [&](uint8_t *& p, size_t & cap, size_t target, const char * tag) {
        if (!p || cap <= target) return;
        const size_t old = cap;
        (void) tqllm_cuda::dev_free(p);
        p = nullptr;
        cap = 0u;
        ck(tqllm_cuda::dev_malloc(&p, target), tag);
        cap = target;
        freed += old - target;
    };
    try {
        shrink_u8(w8_, w8_cap_, tw, "w8 shrink");
        shrink_u8(mx_sw_, mx_sw_cap_, tsw, "mx_sw shrink");
        if (x8_init_ > tx) x8_init_ = tx;
        shrink_u8(x8_, x8_cap_, tx, "x8 shrink");
        if (mx_sx_init_ > tsx) mx_sx_init_ = tsx;
        shrink_u8(mx_sx_, mx_sx_cap_, tsx, "mx_sx shrink");
    } catch (...) {
        free_all_residents(res_, res_used_);
        if (w8_) { (void) tqllm_cuda::dev_free(w8_); w8_ = nullptr; }
        if (mx_sw_) { (void) tqllm_cuda::dev_free(mx_sw_); mx_sw_ = nullptr; }
        if (x8_) { (void) tqllm_cuda::dev_free(x8_); x8_ = nullptr; }
        if (mx_sx_) { (void) tqllm_cuda::dev_free(mx_sx_); mx_sx_ = nullptr; }
        w8_cap_ = mx_sw_cap_ = x8_cap_ = mx_sx_cap_ = x8_init_ = mx_sx_init_ = 0u;
        mxfp8_ = false;
        throw;
    }
    return freed;
}

size_t Fp8Gemm::shrink_x() {
    if (!mxfp8_) return 0u;
    const bool shrink_x8 = x8_cap_ > x8_init_;
    const bool shrink_sx = mx_sx_cap_ > mx_sx_init_;
    if (!shrink_x8 && !shrink_sx) return 0u;
    require_not_capturing(nullptr, "shrink_x");
    ck(cudaDeviceSynchronize(), "shrink sync");
    size_t freed = 0u;
    try {
        if (shrink_x8) {
            const size_t old = x8_cap_;
            (void) tqllm_cuda::dev_free(x8_);
            x8_ = nullptr;
            x8_cap_ = 0u;
            ck(tqllm_cuda::dev_malloc(&x8_, x8_init_), "x8 shrink");
            x8_cap_ = x8_init_;
            freed += old - x8_init_;
        }
        if (shrink_sx) {
            const size_t old = mx_sx_cap_;
            (void) tqllm_cuda::dev_free(mx_sx_);
            mx_sx_ = nullptr;
            mx_sx_cap_ = 0u;
            ck(tqllm_cuda::dev_malloc(&mx_sx_, mx_sx_init_), "mx_sx shrink");
            mx_sx_cap_ = mx_sx_init_;
            freed += old - mx_sx_init_;
        }
    } catch (...) {
        if (x8_) { (void) tqllm_cuda::dev_free(x8_); x8_ = nullptr; }
        if (mx_sx_) { (void) tqllm_cuda::dev_free(mx_sx_); mx_sx_ = nullptr; }
        x8_cap_ = mx_sx_cap_ = x8_init_ = mx_sx_init_ = 0u;
        mxfp8_ = false;
        throw;
    }
    return freed;
}

void Fp8Gemm::quant_x(const __half * x, int ldx, int tok, int k, cudaStream_t s) {
    if (!mxfp8_) throw std::logic_error("fp8 gemm: quant_x requires initialized MXFP8 state");
    if (!x || tok <= 0 || k <= 0 || (k % 32) != 0 || ldx < k)
        throw std::invalid_argument("fp8 gemm: invalid quant_x geometry");
    grow_u8_pair(x8_, x8_cap_, size_t(tok) * size_t(k), "x8 grow",
                 mx_sx_, mx_sx_cap_, mxfp8_scale_bytes(tok, k), "mx_sx grow",
                 s, "quant_x grow");
    launch_quant_mxfp8_rows(x, tok, k, ldx, x8_, mx_sx_, s, "fp8_gemm quant_x");
}

void Fp8Gemm::gemm_mxfp8_packed_f32(const uint8_t * packed_w, int rows, int k, int tok,
                                    float * y, int ldo, cudaStream_t s) {
    if (!packed_w) throw std::invalid_argument("fp8 gemm: invalid packed MXFP8 geometry");
    validate_mxfp8_gemm_args(mxfp8_, x8_, mx_sx_, x8_cap_, mx_sx_cap_, y, rows, k, tok, ldo, "gemm_mxfp8_packed_f32");
    launch_mxfp8_wmma<true, float>(packed_w, nullptr, x8_, mx_sx_, y, rows, k, tok, ldo, s,
                                   "fp8_gemm gemm_mxfp8_packed_f32");
}

void Fp8Gemm::gemm(const void * key, const __half * w, int rows, int k, int tok,
                   __half * y, int ldo, float * sw_out, cudaStream_t s) {
    validate_mxfp8_gemm_args(mxfp8_, x8_, mx_sx_, x8_cap_, mx_sx_cap_, y, rows, k, tok, ldo, "gemm");
    const uint8_t * w8 = nullptr, * mx_sw = nullptr;
    ensure_mxfp8_w(key, w, rows, k, s, w8, mx_sw);
    launch_mxfp8_wmma<false, __half>(w8, mx_sw, x8_, mx_sx_, y, rows, k, tok, ldo, s, "fp8_gemm gemm");
    if (sw_out) {
        const float unit = 1.0f / tqllm_hip::kMxfp8E4M3Max;
        fill_float_k<<<unsigned((rows + 255) / 256), 256, 0, s>>>(sw_out, rows, unit);
        tqllm_hip::check_launch("fp8_gemm compat scales");
    }
}

void Fp8Gemm::gemm_bf16(const void * key, const __half * w, int rows, int k, int tok,
                        __nv_bfloat16 * y, int ldo, cudaStream_t s) {
    validate_mxfp8_gemm_args(mxfp8_, x8_, mx_sx_, x8_cap_, mx_sx_cap_, y, rows, k, tok, ldo, "gemm_bf16");
    const uint8_t * w8 = nullptr, * mx_sw = nullptr;
    ensure_mxfp8_w(key, w, rows, k, s, w8, mx_sw);
    launch_mxfp8_wmma<false, __nv_bfloat16>(w8, mx_sw, x8_, mx_sx_, y, rows, k, tok, ldo, s, "fp8_gemm gemm_bf16");
}

void Fp8Gemm::gemm_f32(const void * key, const __half * w, int rows, int k, int tok,
                       float * y, int ldo, cudaStream_t s) {
    validate_mxfp8_gemm_args(mxfp8_, x8_, mx_sx_, x8_cap_, mx_sx_cap_, y, rows, k, tok, ldo, "gemm_f32");
    const uint8_t * w8 = nullptr, * mx_sw = nullptr;
    ensure_mxfp8_w(key, w, rows, k, s, w8, mx_sw);
    launch_mxfp8_wmma<false, float>(w8, mx_sw, x8_, mx_sx_, y, rows, k, tok, ldo, s, "fp8_gemm gemm_f32");
}

void Fp8Gemm::run(const __half * w, int rows, int k, const __half * x, int ldx, int tok,
                  __half * y, int ldo, cudaStream_t s) {
    quant_x(x, ldx, tok, k, s);
    gemm(nullptr, w, rows, k, tok, y, ldo, nullptr, s);
}

}  // namespace tqllm_cuda
