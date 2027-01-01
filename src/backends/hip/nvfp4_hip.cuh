#pragma once
// Shared native AMD ROCm/HIP wave32 NVF4 (engine id 1018) / GGML_NVFP4G (type 323) device decode primitives,
// dense requantizer hook, and routed-expert kernel launchers (RDNA3 / RDNA4: gfx11xx / gfx12xx).
#include "hip_device.cuh"
#include "mxfp8_hip.cuh"

#include <cstdint>
#include <cstring>

namespace tqllm_hip {

// Invoked by q8_hip.hip's dense_requant_from_fp(dst_fmt == 2).
void dense_requant_nvfp4_from_fp(bool src_bf16, const void * src_dev, uint8_t * dst_w, void * dst_aux,
                                 int rows, int k, cudaStream_t s);

namespace nvfp4 {

// Decode two OCP E2M1 nibbles ({0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign bit 3) directly into packed IEEE FP16x2 bits.
// Low bytes of FP16({0..6}) are all 0x00 (byte 0 of 0x3E3C3800u); high bytes are {00,38,3C,3E,40,42,44,46}.
__device__ __forceinline__ uint32_t nvfp4_e2m1_f16x2(uint32_t n0, uint32_t n1) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sel = ((n0 & 7u) << 8) | ((n1 & 7u) << 24);
    const uint32_t mag = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel);
    return mag | ((n0 & 8u) << 12) | ((n1 & 8u) << 28);
#else
    static constexpr uint16_t kE2M1F16[8] = {0x0000u, 0x3800u, 0x3C00u, 0x3E00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u};
    const uint32_t h0 = uint32_t(kE2M1F16[n0 & 7u]) | ((n0 & 8u) << 12);
    const uint32_t h1 = uint32_t(kE2M1F16[n1 & 7u]) | ((n1 & 8u) << 12);
    return h0 | (h1 << 16);
#endif
}

// Decode 4 bytes (8 interleaved OCP E2M1 nibbles) into 8 packed IEEE FP16 values (uint4 = 4 x FP16x2).
__device__ __forceinline__ uint4 decode_nvfp4_8_u4(uint32_t u) {
    return make_uint4(
        nvfp4_e2m1_f16x2(u & 15u, (u >> 4) & 15u),
        nvfp4_e2m1_f16x2((u >> 8) & 15u, (u >> 12) & 15u),
        nvfp4_e2m1_f16x2((u >> 16) & 15u, (u >> 20) & 15u),
        nvfp4_e2m1_f16x2((u >> 24) & 15u, u >> 28));
}

// Decode 8 bytes (16 interleaved OCP E2M1 nibbles) into 8 packed FP16x2 vectors.
__device__ __forceinline__ void decode_nvfp4_16_h2(uint32_t w0, uint32_t w1, f16x2 (&wh)[8]) {
    const uint4 u0 = decode_nvfp4_8_u4(w0);
    const uint4 u1 = decode_nvfp4_8_u4(w1);
    std::memcpy(wh, &u0, sizeof(u0));
    std::memcpy(wh + 4, &u1, sizeof(u1));
}

__device__ __forceinline__ float decode_e4m3_scalar(uint8_t b) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    return __builtin_amdgcn_cvt_pk_f32_fp8(uint32_t(b), false)[0];
#else
    return tqllm_hip::e4m3_to_f32_sw(b);
#endif
}

#if !defined(__GFX12__)
// Populate a 1 KiB CTA-shared E4M3 -> FP32 LUT in LDS for blockDim.x == 128 or 256.
// Caller must invoke at a CTA-uniform point (before any per-thread early return) followed by __syncthreads().
__device__ __forceinline__ void init_e4m3_f32_lut_128(float (&lut)[256]) {
    const int tid = int(threadIdx.x);
    lut[tid] = tqllm_hip::e4m3_to_f32_sw(uint8_t(tid));
    lut[tid + 128] = tqllm_hip::e4m3_to_f32_sw(uint8_t(tid + 128));
}

__device__ __forceinline__ void init_e4m3_f32_lut_256(float (&lut)[256]) {
    const int tid = int(threadIdx.x);
    lut[tid] = tqllm_hip::e4m3_to_f32_sw(uint8_t(tid));
}
#endif

// Alignment-safe load of a pair of E4M3 group scales for 32-weight block `b` (aux stride may be only 2B aligned).
__device__ __forceinline__ uint16_t load_sc2(const uint8_t * ar, int b) {
    uint16_t sc2 = 0u;
    std::memcpy(&sc2, ar + size_t(b) * 2u, sizeof(sc2));
    return sc2;
}

__device__ __forceinline__ void decode_e4m3_pair(uint16_t sc2, const float * __restrict__ lut, float & s0, float & s1) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    (void) lut;
    const auto p = __builtin_amdgcn_cvt_pk_f32_fp8(uint32_t(sc2), false);
    s0 = p[0];
    s1 = p[1];
#else
    s0 = lut[sc2 & 0xFFu];
    s1 = lut[sc2 >> 8];
#endif
}

__device__ __forceinline__ void decode_nvfp4_32(
    uint4 wv, uint16_t sc2, const float * __restrict__ lut,
    f16x2 (&wh0)[8], f16x2 (&wh1)[8], float & s0, float & s1
) {
    decode_e4m3_pair(sc2, lut, s0, s1);
    decode_nvfp4_16_h2(wv.x, wv.y, wh0);
    decode_nvfp4_16_h2(wv.z, wv.w, wh1);
}

template <bool Vec = true>
__device__ __forceinline__ float dot32_unpacked_acc(
    const f16x2 (&wh0)[8], const f16x2 (&wh1)[8], float s0, float s1,
    const __half * __restrict__ x32, float acc
) {
    const float d0 = Vec ? tqllm_hip::dot16_h2_vec(wh0, x32) : tqllm_hip::dot16_h2_scalar(wh0, x32);
    const float d1 = Vec ? tqllm_hip::dot16_h2_vec(wh1, x32 + 16) : tqllm_hip::dot16_h2_scalar(wh1, x32 + 16);
    return fmaf(d0, s0, fmaf(d1, s1, acc));
}

__device__ __forceinline__ float dot32_acc(
    uint4 wv, uint16_t sc2, const float * __restrict__ lut,
    const __half * __restrict__ x32, float acc
) {
    f16x2 wh0[8], wh1[8];
    float s0, s1;
    decode_nvfp4_32(wv, sc2, lut, wh0, wh1, s0, s1);
    return dot32_unpacked_acc<true>(wh0, wh1, s0, s1, x32, acc);
}

// Routed-expert NVF4 (1018) launchers implemented in nvfp4_experts_hip.hip.
void expert_matvec(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                   int rows, int k, int max_experts, const int * ids, int n, int topk,
                   bool per_expert_input, cudaStream_t s);
void expert_matvec2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                    const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                    int rows, int k, int max_experts, const int * ids, int n, int topk, cudaStream_t s);
void expert_matvec_dedup(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                         int rows, int k, int max_experts, const int * dmap, int groups, cudaStream_t s);
void expert_matvec_dedup2(const void * wa, const void * auxa, const void * wb, const void * auxb,
                          const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                          int rows, int k, int max_experts, const int * dmap, int groups, cudaStream_t s);
void expert_gemm(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                 int rows, int k, const int * counts, const int * groups, int capacity,
                 int experts, int topk, bool per_expert_input, cudaStream_t s);
void expert_gemm_with_host_counts(const void * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                                  int rows, int k, const int * counts, const int * host_counts,
                                  const int * groups, int capacity, int experts, int topk,
                                  bool per_expert_input, cudaStream_t s);
void expert_gemm_clamped_relu_sqr_h(const void * w, const void * aux, const __half * x, __half * y,
                                    int rows, int k, float clamp_scale, const int * counts,
                                    const int * host_counts, const int * groups, int capacity,
                                    int experts, int topk, bool per_expert_input, cudaStream_t s);

}  // namespace nvfp4
}  // namespace tqllm_hip
