#include "mmq_experts.cuh"
#include "device_caps.hpp"

// ggml's GGML_ASSERT / GGML_ABORT end here (tqLLM does not link ggml); the bench links libggml and brings its own
#ifndef TQ_MMQ_LINKS_GGML
#include <cstdarg>
extern "C" void ggml_abort(const char * file, int line, const char * fmt, ...) {
    std::fprintf(stderr, "%s:%d: ", file, line);
    va_list ap; va_start(ap, fmt); std::vfprintf(stderr, fmt, ap); va_end(ap);
    std::fprintf(stderr, "\n"); std::abort();
}
#endif

namespace tqllm_cuda {

// half rows [rows][k] -> block_q8_1_mmq [k / 128][rows], one fp32 scale per 32 (D4: the layout of every i-quant).
// Same arithmetic as ggml's quantize_mmq_q8_1 on the fp32 values of the halves.
// Columns k .. kpad - 1 (kpad: k rounded up to MMQ's 256-wide K step) are written as zeros.
// rows_of != null: blockIdx.z is a slot, blockIdx.x its column (< counts[z]), the row = rows_of[z cap + column]
// LAYOUT 0 = D4 (one FP32 scale per 32), 1 = DS4 (FP16 scale + sum per 32: Q4_K/Q5_K/IQ1_S),
// 2 = D2S6 (FP16 scale per 64 + 6x FP16 sums per 16 for the first 96 values: Q2_K).
template <int LAYOUT = 0>
__device__ __forceinline__ void mmq_quant_row(const __half * __restrict__ x, block_q8_1_mmq * __restrict__ y, int rows, int k,
                                              int row, int i0) {
    const uint2 raw = i0 < k ? *reinterpret_cast<const uint2 *>(x + int64_t(row) * k + i0) : make_uint2(0, 0);
    const float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&raw.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2 *>(&raw.y));
    float amax = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
    constexpr int amax_span = (LAYOUT == 2) ? 8 : 4;  // D2S6: 64 vals (16 lanes); D4/DS4: 32 vals (8 lanes)
#pragma unroll
    for (int o = amax_span; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, o, 32));
    float sum = a.x + a.y + b.x + b.y;
    if constexpr (LAYOUT == 1) {
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFF, sum, o, 32);
    } else if constexpr (LAYOUT == 2) {
#pragma unroll
        for (int o = 2; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFF, sum, o, 32);
    }
    const float d_inv = amax > 0.0f && i0 < k ? 127.0f / amax : 0.0f;
    const float d = d_inv > 0.0f ? 1.0f / d_inv : 0.0f;
    char4 q;
    q.x = roundf(a.x * d_inv); q.y = roundf(a.y * d_inv); q.z = roundf(b.x * d_inv); q.w = roundf(b.y * d_inv);
    block_q8_1_mmq & blk = y[int64_t(i0 / QK8_1_MMQ) * rows + row];
    const int iqs = i0 % QK8_1_MMQ;
    reinterpret_cast<char4 *>(blk.qs)[iqs / 4] = q;
    if constexpr (LAYOUT == 2) {
        if (iqs % 64 == 0) blk.d2s6[iqs / 64] = __float2half_rn(d);
        if (iqs < 96 && (iqs % 16 == 0)) blk.d2s6[2 + iqs / 16] = __float2half_rn(i0 < k ? sum : 0.0f);
    } else if (iqs % 32 == 0) {
        if constexpr (LAYOUT == 1) blk.ds4[iqs / 32] = make_half2(d, i0 < k ? sum : 0.0f);
        else blk.d4[iqs / 32] = d;
    }
}
template <int LAYOUT = 0>
__global__ void mmq_quant_d4_k(const __half * __restrict__ x, block_q8_1_mmq * __restrict__ y, int rows, int k, int kpad) {
    const int row = blockIdx.x;
    const int i0 = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (i0 >= kpad) return;
    mmq_quant_row<LAYOUT>(x, y, rows, k, row, i0);
}
// the rows of a grouped pass: blockIdx.x strides over the slot's rows (a cap x slots grid would launch mostly empty blocks)
template <int LAYOUT = 0>
__global__ void mmq_quant_rows_k(const __half * __restrict__ x, block_q8_1_mmq * __restrict__ y, int rows, int k, int kpad,
                                      const int * __restrict__ rows_of, const int * __restrict__ counts, int cap) {
    const int i0 = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (i0 >= kpad) return;
    const int n = counts[blockIdx.z];
    for (int c = blockIdx.x; c < n; c += gridDim.x) mmq_quant_row<LAYOUT>(x, y, rows, k, rows_of[int64_t(blockIdx.z) * cap + c], i0);
}

static int mmq_kpad(int k) { return (k + MMQ_ITER_K - 1) / MMQ_ITER_K * MMQ_ITER_K; }
size_t mmq_act_bytes(int rows, int k) { return size_t(mmq_kpad(k) / QK8_1_MMQ) * size_t(rows) * sizeof(block_q8_1_mmq); }

void mmq_quantize_act(const __half * x, int rows, int k, void * yq, cudaStream_t s, int layout) {
    if (rows <= 0) return;
    if (k % QK8_1_MMQ) throw std::invalid_argument("mmq_quantize_act: k must be a multiple of 128");
    const int kpad = mmq_kpad(k);
    const dim3 grid(unsigned(rows), unsigned((kpad / 4 + 127) / 128));
    if (layout == 2) mmq_quant_d4_k<2><<<grid, 128, 0, s>>>(x, static_cast<block_q8_1_mmq *>(yq), rows, k, kpad);
    else if (layout == 1) mmq_quant_d4_k<1><<<grid, 128, 0, s>>>(x, static_cast<block_q8_1_mmq *>(yq), rows, k, kpad);
    else if (layout == 0) mmq_quant_d4_k<0><<<grid, 128, 0, s>>>(x, static_cast<block_q8_1_mmq *>(yq), rows, k, kpad);
    else throw std::invalid_argument("mmq_quantize_act: invalid layout");
}

// the rows of a layer-major pass only (rows_of / counts / cap / slots: the pass's groups); rows = the buffer's row count
void mmq_quantize_act_rows(const __half * x, int rows, int k, const int * rows_of, const int * counts, int cap, int slots, void * yq, cudaStream_t s, int layout) {
    if (cap <= 0 || slots <= 0) return;
    if (k % QK8_1_MMQ) throw std::invalid_argument("mmq_quantize_act_rows: k must be a multiple of 128");
    const int kpad = mmq_kpad(k);
    const dim3 grid(unsigned(std::min(cap, 32)), unsigned((kpad / 4 + 127) / 128), unsigned(slots));
    if (layout == 2) mmq_quant_rows_k<2><<<grid, 128, 0, s>>>(x, static_cast<block_q8_1_mmq *>(yq), rows, k, kpad, rows_of, counts, cap);
    else if (layout == 1) mmq_quant_rows_k<1><<<grid, 128, 0, s>>>(x, static_cast<block_q8_1_mmq *>(yq), rows, k, kpad, rows_of, counts, cap);
    else if (layout == 0) mmq_quant_rows_k<0><<<grid, 128, 0, s>>>(x, static_cast<block_q8_1_mmq *>(yq), rows, k, kpad, rows_of, counts, cap);
    else throw std::invalid_argument("mmq_quantize_act_rows: invalid layout");
}

extern TQ_MMQ_RUN(GGML_TYPE_IQ3_S);
extern TQ_MMQ_RUN(GGML_TYPE_IQ3_XXS);
extern TQ_MMQ_RUN(GGML_TYPE_IQ2_S);
extern TQ_MMQ_RUN(GGML_TYPE_IQ2_XS);
extern TQ_MMQ_RUN(GGML_TYPE_IQ2_XXS);
extern TQ_MMQ_RUN(GGML_TYPE_IQ1_S);
extern TQ_MMQ_RUN(GGML_TYPE_IQ4_XS);
extern TQ_MMQ_RUN(GGML_TYPE_IQ4_NL);
extern TQ_MMQ_RUN(GGML_TYPE_Q2_K);
extern TQ_MMQ_RUN(GGML_TYPE_Q3_K);
extern TQ_MMQ_RUN(GGML_TYPE_Q4_K);
extern TQ_MMQ_RUN(GGML_TYPE_Q5_K);
extern TQ_MMQ_RUN(GGML_TYPE_Q6_K);
extern TQ_MMQ_RUN(GGML_TYPE_Q8_0);
extern TQ_MMQ_WARM(GGML_TYPE_IQ3_S);
extern TQ_MMQ_WARM(GGML_TYPE_IQ3_XXS);
extern TQ_MMQ_WARM(GGML_TYPE_IQ2_S);
extern TQ_MMQ_WARM(GGML_TYPE_IQ2_XS);
extern TQ_MMQ_WARM(GGML_TYPE_IQ2_XXS);
extern TQ_MMQ_WARM(GGML_TYPE_IQ1_S);
extern TQ_MMQ_WARM(GGML_TYPE_IQ4_XS);
extern TQ_MMQ_WARM(GGML_TYPE_IQ4_NL);
extern TQ_MMQ_WARM(GGML_TYPE_Q2_K);
extern TQ_MMQ_WARM(GGML_TYPE_Q3_K);
extern TQ_MMQ_WARM(GGML_TYPE_Q4_K);
extern TQ_MMQ_WARM(GGML_TYPE_Q5_K);
extern TQ_MMQ_WARM(GGML_TYPE_Q6_K);
extern TQ_MMQ_WARM(GGML_TYPE_Q8_0);

// Loads every MMQ kernel this file can launch (code + registers) now: lazy loading would otherwise do it at the first
// prefill, after the expert cache took the free memory. Returns the device bytes it cost.
size_t mmq_warm() {
    size_t f0 = 0, f1 = 0, tot = 0; cudaMemGetInfo(&f0, &tot);
    using namespace mmqx;
    warm_type<GGML_TYPE_IQ3_S>(); warm_type<GGML_TYPE_IQ3_XXS>(); warm_type<GGML_TYPE_IQ2_S>();
    warm_type<GGML_TYPE_IQ2_XS>();
    warm_type<GGML_TYPE_IQ4_XS>(); warm_type<GGML_TYPE_IQ4_NL>();
    warm_type<GGML_TYPE_Q2_K>(); warm_type<GGML_TYPE_Q3_K>();
    warm_type<GGML_TYPE_Q4_K>(); warm_type<GGML_TYPE_Q5_K>(); warm_type<GGML_TYPE_Q6_K>();
    warm_type<GGML_TYPE_Q8_0>();
    warm_type<GGML_TYPE_IQ1_S>(); warm_type<GGML_TYPE_IQ2_XXS>();
    mmq_quant_d4_k<0><<<1, 128>>>(nullptr, nullptr, 0, 0, 0);
    mmq_quant_d4_k<1><<<1, 128>>>(nullptr, nullptr, 0, 0, 0);
    mmq_quant_d4_k<2><<<1, 128>>>(nullptr, nullptr, 0, 0, 0);  // k = 0: returns at once, loads the quantizer
    cudaDeviceSynchronize(); cudaGetLastError(); cudaMemGetInfo(&f1, &tot);
    return f0 > f1 ? f0 - f1 : 0;
}

// fmt: u4h_matvec_k's FMT (1 Q4_K, 2 Q3_K, 4 IQ3_S, 5 IQ3_XXS, 6 Q5_K, 7 Q6_K, 8 IQ2_XXS, 9 IQ2_XS, 10 IQ2_S, 11 IQ1_S,
// 12 Q2_K, 13 IQ4_XS, 14 IQ4_NL, 18 Q8_0). rows / k per slot, slot z's rows at z * rows of the bank. yq: mmq_quantize_act
// of ny input rows; column j of slot z reads row groups[z cap + j] / div and writes y[groups[z cap + j] * rows + r].
// counts_host: the slots' column counts (the launch lists only the tiles that hold columns); tiles: a device buffer of
// at least mmq_max_tiles(cap, slots) int2.
namespace {
bool mmq_fmt_info(int fmt, ggml_type & type, int & qk) {
    switch (fmt) {
        case 1: type = GGML_TYPE_Q4_K; qk = ggml_cuda_type_traits<GGML_TYPE_Q4_K>::qk; return true;
        case 2: type = GGML_TYPE_Q3_K; qk = ggml_cuda_type_traits<GGML_TYPE_Q3_K>::qk; return true;
        case 4: type = GGML_TYPE_IQ3_S; qk = ggml_cuda_type_traits<GGML_TYPE_IQ3_S>::qk; return true;
        case 5: type = GGML_TYPE_IQ3_XXS; qk = ggml_cuda_type_traits<GGML_TYPE_IQ3_XXS>::qk; return true;
        case 6: type = GGML_TYPE_Q5_K; qk = ggml_cuda_type_traits<GGML_TYPE_Q5_K>::qk; return true;
        case 7: type = GGML_TYPE_Q6_K; qk = ggml_cuda_type_traits<GGML_TYPE_Q6_K>::qk; return true;
        case 8: type = GGML_TYPE_IQ2_XXS; qk = ggml_cuda_type_traits<GGML_TYPE_IQ2_XXS>::qk; return true;
        case 9: type = GGML_TYPE_IQ2_XS; qk = ggml_cuda_type_traits<GGML_TYPE_IQ2_XS>::qk; return true;
        case 10: type = GGML_TYPE_IQ2_S; qk = ggml_cuda_type_traits<GGML_TYPE_IQ2_S>::qk; return true;
        case 11: type = GGML_TYPE_IQ1_S; qk = ggml_cuda_type_traits<GGML_TYPE_IQ1_S>::qk; return true;
        case 12: type = GGML_TYPE_Q2_K; qk = ggml_cuda_type_traits<GGML_TYPE_Q2_K>::qk; return true;
        case 13: type = GGML_TYPE_IQ4_XS; qk = ggml_cuda_type_traits<GGML_TYPE_IQ4_XS>::qk; return true;
        case 14: type = GGML_TYPE_IQ4_NL; qk = ggml_cuda_type_traits<GGML_TYPE_IQ4_NL>::qk; return true;
        case 18: type = GGML_TYPE_Q8_0; qk = ggml_cuda_type_traits<GGML_TYPE_Q8_0>::qk; return true;
        default: return false;
    }
}
}  // namespace

int mmq_max_tiles(int cap, int slots) { return slots * ((cap + 7) / 8); }
bool mmq_supports(int fmt, int k) {
    // the MMQ kernels are built on the sm_80 int8 tensor-core shapes: below sm_80 they have no device code and leave y
    // unwritten (V100 + UD-IQ4_XS: garbage from layer 0), so the callers take their Volta / SIMT paths there
    if (!tqllm::has_mma_m16n8()) return false;
    ggml_type type; int qk = 0;
    return mmq_fmt_info(fmt, type, qk) && k % qk == 0 && k % QK8_1_MMQ == 0;
}
__global__ void mmq_scatter_resident_k(const int * __restrict__ routed, int total_assigns,
                                         const int * __restrict__ slot_of, int experts, int cap,
                                         int * __restrict__ counts, int * __restrict__ groups) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= total_assigns) return;
    const int e = routed[a];
    if (e < 0 || e >= experts) return;
    const int sl = slot_of[e];
    if (sl < 0 || sl >= experts) return;
    const int pos = atomicAdd(&counts[sl], 1);
    if (pos < cap) groups[int64_t(sl) * cap + pos] = a;
}

__global__ void mmq_build_tiles_k(const int * __restrict__ counts, int slots, int jb,
                                    int2 * __restrict__ tiles, int tiles_bound) {
    __shared__ int warp_sums[8];
    __shared__ int chunk_base;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    if (tid == 0) chunk_base = 0;
    __syncthreads();
    for (int z0 = 0; z0 < slots; z0 += 256) {
        const int z = z0 + tid;
        const int nt = z < slots ? (counts[z] + jb - 1) / jb : 0;
        int inc = nt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up_sync(0xFFFFFFFF, inc, off);
            if (lane >= off) inc += v;
        }
        if (lane == 31) warp_sums[warp] = inc;
        __syncthreads();
        if (warp == 0) {
            int ws = lane < 8 ? warp_sums[lane] : 0;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {  // the whole warp calls the shuffle: its mask must name every lane
                const int v = __shfl_up_sync(0xFFFFFFFF, ws, off);
                if (lane >= off) ws += v;
            }
            if (lane < 8) warp_sums[lane] = ws;
        }
        __syncthreads();
        const int prefix = chunk_base + (warp > 0 ? warp_sums[warp - 1] : 0) + inc;
        const int start = prefix - nt;
        for (int j = 0; j < nt; ++j) tiles[start + j] = make_int2(z, j);
        __syncthreads();  // every warp has read chunk_base before it moves
        if (tid == 255) chunk_base += warp_sums[7];
        __syncthreads();
    }
    const int total = chunk_base;
    for (int i = total + tid; i < tiles_bound; i += 256) tiles[i] = make_int2(-1, 0);
}

__global__ void mmq_zero_staged_k(int experts, int stage_k, int cap, int * __restrict__ idx_out,
                                      int * __restrict__ cnt_out, int * __restrict__ tail_out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= experts) return;
    cnt_out[i] = 0;
    tail_out[i] = 0;
    const int g = i / stage_k, sl = i - g * stage_k;
    idx_out[size_t(g) * stage_k * (1 + size_t(cap)) + sl] = 0;
}

__global__ void mmq_scatter_staged_k(const int * __restrict__ routed, int total_assigns, int tail_start,
                                       int experts, int stage_k, int cap,
                                       int * __restrict__ idx_out, int * __restrict__ cnt_out, int * __restrict__ tail_out) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= total_assigns) return;
    const int e = routed[a];
    if (e < 0 || e >= experts) return;
    atomicAdd(&cnt_out[e], 1);
    if (a >= tail_start) atomicAdd(&tail_out[e], 1);
    const int g = e / stage_k, sl = e - g * stage_k;
    const int w_g = min(stage_k, experts - g * stage_k);
    const size_t at_g = size_t(g) * stage_k * (1 + size_t(cap));
    const int pos = atomicAdd(&idx_out[at_g + sl], 1);
    if (pos < cap) idx_out[at_g + w_g + size_t(sl) * cap + pos] = a;
}

void mmq_build_resident_pass(const int * routed, int total_assigns, const int * slot_of, int experts,
                             int cap, int * counts, int * groups, cudaStream_t s) {
    if (experts <= 0) return;
    cudaMemsetAsync(counts, 0, size_t(experts) * sizeof(int), s);
    if (total_assigns <= 0) return;
    mmq_scatter_resident_k<<<(total_assigns + 255) / 256, 256, 0, s>>>(routed, total_assigns, slot_of, experts, cap, counts, groups);
}

void mmq_build_staged_passes(const int * routed, int total_assigns, int tail_start, int experts,
                             int stage_k, int cap, int * idx_out, int * cnt_out, int * tail_out, cudaStream_t s) {
    if (experts <= 0 || stage_k <= 0) return;
    mmq_zero_staged_k<<<(experts + 255) / 256, 256, 0, s>>>(experts, stage_k, cap, idx_out, cnt_out, tail_out);
    if (total_assigns <= 0) return;
    mmq_scatter_staged_k<<<(total_assigns + 255) / 256, 256, 0, s>>>(
        routed, total_assigns, tail_start, experts, stage_k, cap, idx_out, cnt_out, tail_out);
}

void mmq_build_tiles_device(const int * counts, int slots, int jb, int2 * tiles, int tiles_bound, cudaStream_t s) {
    if (tiles_bound <= 0 || slots <= 0 || jb <= 0) return;
    mmq_build_tiles_k<<<1, 256, 0, s>>>(counts, slots, jb, tiles, tiles_bound);
}

bool mmq_expert_gemm(int fmt, const uint8_t * codes, const void * rec, bool tiled, int rows, int k, const int * counts,
                     const int * counts_host, const int * groups, int cap, int slots, int div, const void * yq, int ny,
                     __nv_bfloat16 * y, int2 * tiles, int tiles_cap, cudaStream_t s, const __nv_bfloat16 * gate, __half * act,
                     int total_assigns, float swiglu_clamp) {
    if (!tqllm::has_mma_m16n8()) return false;  // no device code below sm_80 (see mmq_supports)
    ggml_type type; int qk = 0;
    if (!mmq_fmt_info(fmt, type, qk)) return false;
    if (k % qk || k % QK8_1_MMQ || cap <= 0 || slots <= 0) return false;
    const tq_u4h_desc du = {static_cast<const uint8_t *>(rec), k / qk, k / 32, tiled ? 1 : 0, nullptr, nullptr, 0};
    const tq_grp_desc dg = {counts, groups, cap, div, tiles, gate, act, y, swiglu_clamp, 0};
    const mmq_args a = {reinterpret_cast<const char *>(codes), type, static_cast<const int *>(yq), groups, counts,
                        reinterpret_cast<float *>(y), nullptr,
                        k, rows, cap, k / qk, ny, rows,
                        slots, slots, int64_t(rows) * (k / qk), 0, 0,
                        1, 1, 0, 0, 0,
                        cap, cap};
    const mmqx::RunArgs r = {a, counts_host, slots, tiles, tiles_cap, du, dg, total_assigns};
    switch (type) {
        case GGML_TYPE_IQ3_S: mmqx::run_type<GGML_TYPE_IQ3_S>(r, s); break;
        case GGML_TYPE_IQ3_XXS: mmqx::run_type<GGML_TYPE_IQ3_XXS>(r, s); break;
        case GGML_TYPE_IQ2_S: mmqx::run_type<GGML_TYPE_IQ2_S>(r, s); break;
        case GGML_TYPE_IQ2_XS: mmqx::run_type<GGML_TYPE_IQ2_XS>(r, s); break;
        case GGML_TYPE_IQ2_XXS: mmqx::run_type<GGML_TYPE_IQ2_XXS>(r, s); break;
        case GGML_TYPE_IQ1_S: mmqx::run_type<GGML_TYPE_IQ1_S>(r, s); break;
        case GGML_TYPE_IQ4_XS: mmqx::run_type<GGML_TYPE_IQ4_XS>(r, s); break;
        case GGML_TYPE_IQ4_NL: mmqx::run_type<GGML_TYPE_IQ4_NL>(r, s); break;
        case GGML_TYPE_Q2_K: mmqx::run_type<GGML_TYPE_Q2_K>(r, s); break;
        case GGML_TYPE_Q3_K: mmqx::run_type<GGML_TYPE_Q3_K>(r, s); break;
        case GGML_TYPE_Q4_K: mmqx::run_type<GGML_TYPE_Q4_K>(r, s); break;
        case GGML_TYPE_Q5_K: mmqx::run_type<GGML_TYPE_Q5_K>(r, s); break;
        case GGML_TYPE_Q6_K: mmqx::run_type<GGML_TYPE_Q6_K>(r, s); break;
        case GGML_TYPE_Q8_0: mmqx::run_type<GGML_TYPE_Q8_0>(r, s); break;
        default: return false;
    }
    return true;
}

bool mmq_expert_gemm_pair(int fmt, const uint8_t * gate_codes, const void * gate_rec,
                          const uint8_t * up_codes, const void * up_rec, bool tiled, int rows, int k,
                          const int * counts, const int * counts_host, const int * groups, int cap, int slots,
                          int div, const void * yq, int ny, __half * act, int2 * tiles, int tiles_cap,
                          cudaStream_t s, int total_assigns, float swiglu_clamp) {
    if (!tqllm::has_mma_m16n8() || (rows % 64) != 0) return false;
    ggml_type type; int qk = 0;
    if (!mmq_fmt_info(fmt, type, qk) || type != GGML_TYPE_IQ4_XS) return false;
    if (k % qk || k % QK8_1_MMQ || cap <= 0 || slots <= 0 || !act || !up_codes || !up_rec) return false;
    auto * y_base = reinterpret_cast<__nv_bfloat16 *>(act);  // act aliases gate/up layout when y_base matches dst base
    const tq_u4h_desc du = {static_cast<const uint8_t *>(gate_rec), k / qk, k / 32, tiled ? 1 : 0,
                            static_cast<const uint8_t *>(up_rec), reinterpret_cast<const char *>(up_codes), 64};
    const tq_grp_desc dg = {counts, groups, cap, div, tiles, nullptr, act, y_base, swiglu_clamp, 1};
    const mmq_args a = {reinterpret_cast<const char *>(gate_codes), type, static_cast<const int *>(yq), groups, counts,
                        reinterpret_cast<float *>(y_base), nullptr,
                        k, rows, cap, k / qk, ny, rows,
                        slots, slots, int64_t(rows) * (k / qk), 0, 0,
                        1, 1, 0, 0, 0,
                        cap, cap};
    mmqx::run_type<GGML_TYPE_IQ4_XS>(mmqx::RunArgs{a, counts_host, slots, tiles, tiles_cap, du, dg, total_assigns}, s);
    return true;
}

}  // namespace tqllm_cuda
