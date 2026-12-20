// dispatch.cu: the X3 codec dispatch table and element-wise cast helpers. Kernel-family instantiations live in
// x3_legacy_gemv.cu, x3_reconstruct.cu, x3_window.cu, and x3_moe_window.cu (AGENTS.md rule 12).
#include "x3_dispatch_internal.cuh"
#include "x3.cuh"
#include "x3_record.hpp"
#include "debug.hpp"

namespace tqllm {
namespace x3 {
namespace {

bool x3_use_x3v() {
    static const bool v = tqllm::debug_on("x3v") || tqllm::debug_on("x3sq");
    return v;
}

template <int KH>
constexpr auto mul1_window_fn() -> void (*)(const XwList&, const half*, __nv_bfloat16*, int, cudaStream_t) {
    if constexpr (KH != 2) return &x3_mul1_window<KH>;
    else return nullptr;
}

template <int KH>
constexpr auto mul1_window_f32_fn() -> void (*)(const XwList&, const half*, float*, int, cudaStream_t) {
    if constexpr (KH != 2) return &x3_mul1_window_f32<KH>;
    else return nullptr;
}

template <int KH>
constexpr auto mul1_moe_fn() -> void (*)(const XwMoeList*, int, int, int, int, int, __nv_bfloat16*, int, cudaStream_t) {
    if constexpr (KH != 2) return &x3_mul1_moe<KH>;
    else return nullptr;
}

template <int KH>
constexpr auto mul1_pmoe_fn() -> void (*)(const XwMoeList*, int, int, int, int, const half*, __nv_bfloat16*, cudaStream_t) {
    if constexpr (KH != 2) return &x3_mul1_pmoe<KH>;
    else return nullptr;
}

template <int KH>
constexpr auto mul1_pmoe_wide_fn() -> void (*)(const XwMoeList*, int, int, int, int, const half*, __nv_bfloat16*, cudaStream_t) {
    if constexpr (KH != 2) return &x3_mul1_pmoe_wide<KH>;
    else return nullptr;
}

template <int KH>
constexpr X3Codec mul1_row(const char* name) {
    return {X3_CODEC_MUL1, 8 * KH, name, true, KH != 2,
            &x3_mul1_gemv<KH>, &x3_mul1_dequant<KH>, &x3_mul1_dequant_rows<KH>,
            &x3_mul1_dequant_rows_range<KH>, &x3_mul1_dequant_rows_i8<KH>, &x3_mul1_ws_bytes<KH>,
            mul1_window_fn<KH>(), mul1_window_f32_fn<KH>(),
            mul1_moe_fn<KH>(), mul1_pmoe_fn<KH>(), mul1_pmoe_wide_fn<KH>()};
}

const X3Codec kTable[] = {
    mul1_row<2>("mul1-K1.0"),  mul1_row<3>("mul1-K1.5"), mul1_row<4>("mul1-K2.0"),
    mul1_row<5>("mul1-K2.5"),  mul1_row<6>("mul1-K3.0"), mul1_row<7>("mul1-K3.5"),
    mul1_row<8>("mul1-K4.0"),  mul1_row<10>("mul1-K5.0"), mul1_row<12>("mul1-K6.0"),
    {2, 128, "testscalar-K8.0", false, true,
     &x3_testscalar_gemv, &x3_testscalar_dequant, &x3_testscalar_dequant_rows,
     &x3_testscalar_dequant_rows_range, &x3_testscalar_dequant_rows_i8, &x3_testscalar_ws_bytes,
     nullptr, nullptr, nullptr, nullptr, nullptr},
};

__global__ void x3_cast_h_f32_kernel(const half* __restrict__ src, float* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void x3_copy_strided_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                       int part_rows, int ld, int off, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // over n * part_rows
    if (i >= total) return;
    const int t = i / part_rows, c = i % part_rows;
    dst[size_t(t) * ld + off + c] = __float2bfloat16(src[i]);
}

}  // namespace

bool x3_window_enabled() { return !x3_use_x3v(); }

const X3Codec* x3_codec_table(int& count) {
    count = int(sizeof(kTable) / sizeof(kTable[0]));
    return kTable;
}

void x3_cast_h_f32(const half* src, float* dst, int n, cudaStream_t stream) {
    if (n > 0) x3_cast_h_f32_kernel<<<(n + 255) / 256, 256, 0, stream>>>(src, dst, n);
}

void x3_copy_f32_bf16_strided(const float* src, __nv_bfloat16* dst, int part_rows, int ld, int off, int n,
                              cudaStream_t stream) {
    const int total = n * part_rows;
    if (total > 0) x3_copy_strided_kernel<<<(total + 255) / 256, 256, 0, stream>>>(src, dst, part_rows, ld, off, total);
}

}  // namespace x3
}  // namespace tqllm
