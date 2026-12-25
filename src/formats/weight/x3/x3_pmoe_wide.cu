// Wide K-tiled prompt-chunk MoE GEMV for X3 codecs (split into its own TU per AGENTS.md rule 12).
// Processes N = XW_PMOE_WIDE_N (64) assignments per decoded trellis tile (WNT = 1, 8 warps = 128 output cols/item)
// by tiling K in 16-slice (256-half) SMEM slabs (33.9 KiB static SMEM -> 2 blocks/SM on sm_86, 0 register spills).
// Preserves the exact FOLD = 2 FP32 accumulation order of xw_pmoe_gemv (bit-level parity with narrow pmoe) while
// cutting trellis global reads and mul1 decode ALU by 4x on heavy prefill experts.
#include "x3_dispatch_internal.cuh"
#include "codec_mul1.cuh"
#include "moe_window.cuh"
#include "x3.cuh"

namespace tqllm {
namespace x3 {
namespace {

template <class Codec>
__global__ void __launch_bounds__(256) xw_pmoe_wide_gemv(const XwPmoeList* __restrict__ Lg) {
    constexpr int NB = XW_PMOE_WIDE_N / 8;         // 8 batch halves (64 tokens)
    constexpr int N_W = XW_PMOE_WIDE_N;            // 64
    constexpr int WNT_W = 1;                       // 16 output cols per warp (128 per block)
    constexpr int COLS_BLK = XW_PMOE_WIDE_COLS;    // 128
    constexpr int K_TILE = 16;                     // 16 k-slices (256 halfs) per SMEM slab
    constexpr int A_STRIDE = K_TILE * 8 + 4;       // +4 u32 bank skew -> conflict-free LDS
    constexpr int PF = 2;
    constexpr int FOLD = XwGeom::FOLD;             // 2 (matches xw_pmoe_item exact FP32 fold cadence)
    constexpr bool PACKED = Codec::packed_wnt(WNT_W);
    constexpr int TWORDS = Codec::u32words;
    constexpr int RAW_LOADS = Codec::loads(WNT_W);
    constexpr int LOADS = (RAW_LOADS > 0) ? RAW_LOADS : 1;
    constexpr int LD_LANES = (RAW_LOADS > 0) ? Codec::ld_lanes_wnt(WNT_W) : TWORDS;
    constexpr int LSTRIDE = (RAW_LOADS > 0) ? Codec::ld_stride_wnt(WNT_W) : TWORDS;

    __shared__ XwPart P;
    __shared__ int base;
    __shared__ __align__(16) uint32_t s_a[N_W * A_STRIDE];

    const int items = Lg->items;
    const int cols = Lg->cols;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r0 = lane >> 2, c_off = lane & 3;
    const typename Codec::Lane codec(lane);
    const half2 hzero = __half2half2(__ushort_as_half(0));
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int col_u4 = cols / 8;

    for (int item = blockIdx.x; item < items; item += gridDim.x) {
        if (threadIdx.x == 0) {
            int lo = 0, hi = Lg->count - 1;
            while (lo < hi) {
                const int mid = (lo + hi + 1) / 2;
                if (Lg->p[mid].item0 <= item) lo = mid;
                else hi = mid - 1;
            }
            P = Lg->p[lo];
            base = P.item0;
        }
        __syncthreads();

        const int litem = item - base;
        const int ntiles = P.rows / 16;
        const int groups = P.rows / COLS_BLK;
        const int group = litem % groups, kp = litem / groups;
        const int k_slices = cols / 16 / P.kparts;
        const int ks0 = kp * k_slices;
        const int tile0 = (group * 8 + warp) * WNT_W;
        const size_t slice_stride = (size_t) ntiles * TWORDS;
        const uint32_t* bp = P.B + (size_t) x3_tile_offset(ks0, tile0, ntiles) * TWORDS + lane;
        const int nv = P.nv;

        auto ld_b = [&](int ks, int l) -> uint32_t {
            if constexpr (LD_LANES < 32)
                return lane < LD_LANES ? __ldcs(bp + (size_t) ks * slice_stride + l * LSTRIDE) : 0u;
            else
                return __ldcs(bp + (size_t) ks * slice_stride + l * LSTRIDE);
        };

        FragCh ch[NB];
        float2 acc[NB][2];
        #pragma unroll
        for (int h = 0; h < NB; ++h) {
            ch[h][0] = ch[h][1] = hzero;
            acc[h][0] = acc[h][1] = make_float2(0.f, 0.f);
        }

        for (int ks_base = 0; ks_base < k_slices; ks_base += K_TILE) {
            const int cur_ks = min(K_TILE, k_slices - ks_base);
            const int cur_u4 = cur_ks * 2;
            uint32_t pf[PF][LOADS];
            #pragma unroll
            for (int d = 0; d < PF; ++d)
                if (d < cur_ks) {
                    #pragma unroll
                    for (int l = 0; l < LOADS; ++l) pf[d][l] = ld_b(ks_base + d, l);
                }
            const uint4* src = reinterpret_cast<const uint4*>(P.A) + (size_t) (ks0 + ks_base) * 2;
            const int tot_u4 = N_W * cur_u4;
            for (int idx = threadIdx.x; idx < tot_u4; idx += 256) {
                const int r = idx / cur_u4, c = idx % cur_u4;
                reinterpret_cast<uint4*>(s_a + r * A_STRIDE)[c] = (r < nv) ? src[(size_t) r * col_u4 + c] : zero4;
            }
            __syncthreads();

            for (int ib = 0; ib < cur_ks; ib += PF) {
                #pragma unroll
                for (int d = 0; d < PF; ++d) {
                    const int i = ib + d;
                    if (i >= cur_ks) break;
                    uint32_t bw[LOADS];
                    #pragma unroll
                    for (int l = 0; l < LOADS; ++l) bw[l] = pf[d][l];
                    if (i + PF < cur_ks) {
                        #pragma unroll
                        for (int l = 0; l < LOADS; ++l) pf[d][l] = ld_b(ks_base + i + PF, l);
                    }
                    FragB f0, f1;
                    codec.template tile<PACKED>(bw, 0, f0, f1);
                    const int col_w = i * 8 + c_off;
                    #pragma unroll
                    for (int h = 0; h < NB; ++h) {
                        const uint32_t* ap = s_a + (r0 + 8 * h) * A_STRIDE + col_w;
                        xw_mma(f0, f1, ap[0], ap[4], ch[h]);
                    }
                    if ((i + 1) % FOLD == 0 || i + 1 == cur_ks) {
                        #pragma unroll
                        for (int h = 0; h < NB; ++h)
                            #pragma unroll
                            for (int f = 0; f < 2; ++f) {
                                acc[h][f].x += __low2float(ch[h][f]);
                                acc[h][f].y += __high2float(ch[h][f]);
                                ch[h][f] = hzero;
                            }
                    }
                }
            }
            __syncthreads();
        }

        float* out = P.P + (size_t) kp * N_W * P.rows + tile0 * 16;
        const int g = lane >> 2, q2 = 2 * (lane & 3);
        #pragma unroll
        for (int h = 0; h < NB; ++h)
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                const int col = f * 8 + g, r = 8 * h + q2;
                if (r < nv) out[(size_t) r * P.rows + col] = acc[h][f].x;
                if (r + 1 < nv) out[(size_t) (r + 1) * P.rows + col] = acc[h][f].y;
            }
        if (item + gridDim.x < items) __syncthreads();
    }
}

template <class Codec>
void xw_pmoe_wide_matvec(const XwPmoeList* L, int parts, int rows, int cols, int kparts, const half* x,
                         __nv_bfloat16* y, cudaStream_t s) {
    constexpr int n = XW_PMOE_WIDE_N;
    const int dev = xw_current_device();
    static XwOccCache occ[kXwMaxDevices];
    const int resident = occ[dev].resident(xw_pmoe_wide_gemv<Codec>, 0, xw_device_sms(dev));
    const int items = parts * (rows / XW_PMOE_WIDE_COLS) * kparts;
    xw_pmoe_had_in<<<ceil_div(parts * n * cols / 128, 8), 256, 0, s>>>(L, x);
    xw_pmoe_wide_gemv<Codec><<<min(items, resident), 256, 0, s>>>(L);
    xw_pmoe_out<<<ceil_div(parts * n * rows / 128, 8), 256, 0, s>>>(L, y);
}

}  // namespace

template <int KH>
void x3_mul1_pmoe_wide(const XwPmoeList* L, int parts, int rows, int cols, int kparts, const half* x,
                       __nv_bfloat16* y, cudaStream_t stream) {
    xw_pmoe_wide_matvec<Mul1Codec<KH>>(L, parts, rows, cols, kparts, x, y, stream);
}

#define INST_PMOE_WIDE(KH)                                                                                             \
    template void x3_mul1_pmoe_wide<KH>(const XwPmoeList*, int, int, int, int, const half*, __nv_bfloat16*,            \
                                        cudaStream_t);

INST_PMOE_WIDE(2)
INST_PMOE_WIDE(3)
INST_PMOE_WIDE(4)
INST_PMOE_WIDE(5)
INST_PMOE_WIDE(6)
INST_PMOE_WIDE(7)
INST_PMOE_WIDE(8)
INST_PMOE_WIDE(10)
INST_PMOE_WIDE(12)

#undef INST_PMOE_WIDE

}  // namespace x3
}  // namespace tqllm
