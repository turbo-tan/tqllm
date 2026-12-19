#pragma once
// quant.cu split for build parallelism (AGENTS.md rule 12): the u4h-family kernel templates (quant_u4h.inc) and the
// shared device constants, included by quant.cu, quant_experts.cu, quant_i8.cu and quant_u4h_*.cu. Templates and
// device data only: a non-template kernel here would be compiled into every one of those files.
#include "quant_common.cuh"

namespace {

using namespace tqllm_cuda;

#include "quant_u4h.inc"
} // namespace

namespace tqllm_cuda {
// Per-shape row tiling for <= 8 columns (u4h_tune; bit-identical for every MT), one map per format, keyed by
// (rows, k * 2 + wide): one column (decode) and 2..8 columns (verify) are timed apart - the 8-column winner applied to
// one column ran MiniMax's 6144 x 6144 shared experts at ~150 GB/s instead of ~280 on a GB10.
inline std::mutex & u4h_tuned_mutex() {
    static std::mutex mu;
    return mu;
}

inline std::atomic<uint64_t> & u4h_tuned_gen() {
    static std::atomic<uint64_t> g{1};
    return g;
}

template <int FMT>
inline std::map<std::tuple<int, int, int>, int> & u4h_tuned() {  // inline: one map per format for every file
    static std::map<std::tuple<int, int, int>, int> m;
    return m;
}

// Dense u4h-family matvec launcher: defined in quant_u4h_launch.cuh and instantiated once per (output type, format)
// in quant_u4h_{k,k6_iq3,iq2,iq4}.cu, so its ~20 kernels per format build in parallel.
template <class OUT, int FMT = 0, bool DT = false>
void u4h_launch(const uint8_t * w4, const __half2 * sm, const __half * xh, OUT * y, int rows, int k, int ncols,
                cudaStream_t s, int mt = -1, const uint32_t * rid = nullptr, int ldy = 0);

// the c_tiled_experts copy of the file that defines it (each file has its own __constant__); set_tiled_experts calls all
void quant_i8_set_tiled(int v);
void quant_iq1s_dedup_set_tiled(int v);

// Dedicated dedup grouped expert matvec / paired gate+up for IQ1_S (FMT 11) and IQ1_M (FMT 17) (quant_u4h_iq1s_dedup.cu).
void k_iq1s_expert_matvec_dedup(const uint8_t * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                                int rows, int cols, const int * dmap, int groups, int mt, cudaStream_t stream);
void k_iq1s_expert_matvec_dedup2(const uint8_t * wa, const void * auxa, const uint8_t * wb, const void * auxb,
                                 const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                                 int rows, int cols, const int * dmap, int groups, int mt, bool pf, cudaStream_t stream);
void k_iq1m_expert_matvec_dedup(const uint8_t * w, const void * aux, const __half * x, __nv_bfloat16 * y,
                                int rows, int cols, const int * dmap, int groups, int mt, cudaStream_t stream);
void k_iq1m_expert_matvec_dedup2(const uint8_t * wa, const void * auxa, const uint8_t * wb, const void * auxb,
                                 const __half * x, __nv_bfloat16 * ya, __nv_bfloat16 * yb,
                                 int rows, int cols, const int * dmap, int groups, int mt, bool pf, cudaStream_t stream);

// Dedicated vector-dot grouped expert matvec for IQ1_S (11) and IQ2_XXS (8), n = 1..8 (quant_iq_vec.cu).
bool k_iq_vec_matvec(int fmt, const uint8_t * w, const void * aux, const __half * x,
                     __nv_bfloat16 * y, int rows, int cols, const int * ids, int n, int topk,
                     bool per_expert_input, bool tiled, cudaStream_t stream);
bool k_iq_vec_matvec2(int fmt, const uint8_t * wa, const void * auxa,
                      const uint8_t * wb, const void * auxb, const __half * x,
                      __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, int cols,
                      const int * ids, int n, int topk, bool tiled, cudaStream_t stream);
bool k_iq_vec_matvec_dedup(int fmt, const uint8_t * w, const void * aux, const __half * x,
                           __nv_bfloat16 * y, int rows, int cols, const int * dmap, int groups,
                           bool tiled, cudaStream_t stream);
bool k_iq_vec_matvec_dedup2(int fmt, const uint8_t * wa, const void * auxa,
                            const uint8_t * wb, const void * auxb, const __half * x,
                            __nv_bfloat16 * ya, __nv_bfloat16 * yb, int rows, int cols,
                            const int * dmap, int groups, bool tiled, cudaStream_t stream);

template <int ITEMS>
__device__ __forceinline__ void u4h_topk16_merge_body(const float * cv, const uint32_t * ci, int ncand, int row,
                                                      float * out_vals, uint32_t * out_idx) {
    __shared__ float sv[8][16];
    __shared__ uint32_t si[8][16];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float * v = cv + int64_t(row) * ncand;
    const uint32_t * ix = ci + int64_t(row) * ncand;
    float mv[ITEMS];
    uint32_t mi[ITEMS];
    const int base = warp * 32 * ITEMS;
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        const int i = base + lane + j * 32;
        mv[j] = i < ncand ? v[i] : -CUDART_INF_F;
        mi[j] = i < ncand ? ix[i] : 0xffffffffu;
    }
    float lv = CUDART_INF_F;
    uint32_t li = 0xffffffffu;
    for (int r = 0; r < 16; ++r) {
        float bv = -CUDART_INF_F;
        uint32_t bi = 0xffffffffu;
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            const float a = mv[j];
            const uint32_t id = mi[j];
            if ((a < lv || (a == lv && id > li)) && (a > bv || (a == bv && id < bi))) {
                bv = a;
                bi = id;
            }
        }
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) { sv[warp][r] = bv; si[warp][r] = bi; }
        lv = bv;
        li = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float c_v[4];
        uint32_t c_i[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k2 = lane + j * 32;
            c_v[j] = sv[k2 >> 4][k2 & 15];
            c_i[j] = si[k2 >> 4][k2 & 15];
        }
        float glv = CUDART_INF_F;
        uint32_t gli = 0xffffffffu;
        for (int r = 0; r < 16; ++r) {
            float bv = -CUDART_INF_F;
            uint32_t bi = 0xffffffffu;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float a = c_v[j];
                const uint32_t id = c_i[j];
                if ((a < glv || (a == glv && id > gli)) && (a > bv || (a == bv && id < bi))) {
                    bv = a;
                    bi = id;
                }
            }
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                out_vals[r] = bv;
                out_idx[r] = bi;
            }
            glv = bv;
            gli = bi;
        }
    }
}
} // namespace tqllm_cuda
