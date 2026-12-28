// Inkling-2-Mini small kernels (see inkling2_kernels.cuh). Correctness first: simple one-block-per-token shapes.
#include "common.cuh"  // tensor-core / async-copy helpers (Volta: sm70_compat.cuh)
#include "common_kernels.cuh"
#include "inkling2_kernels.cuh"
#include "inkling2_kernels_dev.cuh"
#include "inkling2_attention_body.cuh"
#include "tqt_decode.cuh"

#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace tqllm_cuda::inkling2 {
void attn_res(const States & st, const float * q, int nq, float * out, int n, int D, float * scratch, cudaStream_t s) {
    attn_res_norm(st, q, nq, out, nullptr, nullptr, n, D, 0.0f, scratch, s);
}
void rms_norm(const float * x, const float * w, float * y32, __nv_bfloat16 * y16, int n, int D, float eps, cudaStream_t s) {
    if (n <= 0) return;
    rms_norm_k<<<n, 256, 0, s>>>(x, w, y32, y16, D, eps);
}
void to_bf16(const float * x, __nv_bfloat16 * y, size_t n, cudaStream_t s) {
    tqllm_cuda::common::f32_to_bf16(x, y, int64_t(n), s);
}
void to_f32(const __nv_bfloat16 * x, float * y, size_t n, cudaStream_t s) {
    tqllm_cuda::common::bf16_to_f32(x, y, int64_t(n), s);
}
void embed(const __nv_bfloat16 * table, const int * ids, const float * w, float * y, int n, int D, float eps, cudaStream_t s) {
    if (n <= 0) return;
    embed_k<<<n, 256, 0, s>>>(table, ids, w, y, D, eps);
}
void conv_static(const __nv_bfloat16 * x, const float * w, float * state, float * y32, __nv_bfloat16 * y16, int n, int C, cudaStream_t s,
                 const float * add, bool round_sum, __nv_bfloat16 * hist) {
    if (n <= 0) return;
    if (n <= kSmallN) { conv_static_k<<<(C + 255) / 256, 256, 0, s>>>(x, w, state, y32, y16, n, C, add, round_sum, hist); return; }
    if (hist) throw std::runtime_error("inkling2 conv: input history only for few-token calls");
    conv_static_par_k<<<dim3((C + 255) / 256, n), 256, 0, s>>>(x, w, state, y32, y16, n, C, add, round_sum);
    conv_state_k<<<(C + 255) / 256, 256, 0, s>>>(x, state, n, C);
}
void conv_dynamic(const __nv_bfloat16 * x, const float * stat, const __nv_bfloat16 * dyn, float * state, __nv_bfloat16 * y16, int n, int C, cudaStream_t s,
                  __nv_bfloat16 * hist) {
    if (n <= 0) return;
    if (n <= kSmallN) { conv_dynamic_k<<<(C + 255) / 256, 256, 0, s>>>(x, stat, dyn, state, y16, n, C, hist); return; }
    if (hist) throw std::runtime_error("inkling2 conv: input history only for few-token calls");
    conv_dynamic_par_k<<<dim3((C + 255) / 256, n), 256, 0, s>>>(x, stat, dyn, state, y16, n, C);
    conv_state_k<<<(C + 255) / 256, 256, 0, s>>>(x, state, n, C);
}
void msg_gate_in(const float * h, const float * m, __nv_bfloat16 * z, int n, int D, float eps, cudaStream_t s) {
    if (D > kMgiThreads * kMgiPer) throw std::runtime_error("inkling2 msg_gate_in: D too large");
    if (n <= 0) return;
    msg_gate_in_k<<<n, kMgiThreads, 0, s>>>(h, m, z, D, eps);
}
void msg_gate_out(const __nv_bfloat16 * g, const __nv_bfloat16 * FT, const __nv_bfloat16 * GT, const float * h, const float * m, float * y, int n, int D,
                  int rank, cudaStream_t s) {
    if (n <= 0) return;
    if (n >= kMgoTok)
        msg_gate_out_tile_k<<<dim3((D + kMgoChan - 1) / kMgoChan, (n + kMgoTok - 1) / kMgoTok), kMgoChan, kMgoTok * rank * int(sizeof(float)), s>>>(
            g, FT, GT, h, m, y, n, D, rank);
    else
        msg_gate_out_k<<<dim3((D + 255) / 256, n), 256, rank * sizeof(float), s>>>(g, FT, GT, h, m, y, D, rank);
}
__global__ void msg_gate_combine_k(const float * fa, const float * h, const float * m, float * y, int n, int D) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(n) * D) return;
    const size_t t = i / D, c = i % D;
    y[i] = (1.0f - tanhf(fa[t * 2 * D + c])) * h[i] + tanhf(fa[t * 2 * D + D + c]) * m[i];
}
void msg_gate_combine(const float * fa, const float * h, const float * m, float * y, int n, int D, cudaStream_t s) {
    if (n > 0) msg_gate_combine_k<<<grid_of(size_t(n) * D), 256, 0, s>>>(fa, h, m, y, n, D);
}
void add(const float * a, const float * b, float * y, size_t n, bool round_bf16, cudaStream_t s) {
    if (n) add_k<<<grid_of(n), 256, 0, s>>>(a, b, y, n, round_bf16); }
void moe_combine(const __nv_bfloat16 * y, const float * wts, __nv_bfloat16 * out, int n, int D, int topk, cudaStream_t s) {
    if (n > 0) moe_combine_k<<<dim3((D + 255) / 256, n), 256, 0, s>>>(y, wts, out, D, topk);
}
void moe_combine_grouped(const __nv_bfloat16 * yg, const int * order, int A, const float * wts, __nv_bfloat16 * out, int n, int D, int topk, int * inv,
                         cudaStream_t s) {
    if (n <= 0) return;
    inv_order_k<<<(A + 255) / 256, 256, 0, s>>>(order, A, inv);
    moe_combine_grouped_k<<<dim3((D + 255) / 256, n), 256, 0, s>>>(yg, inv, wts, out, D, topk);
}
void softcap(float * x, size_t n, float c, cudaStream_t s) {
    if (n) softcap_k<<<grid_of(n), 256, 0, s>>>(x, n, c); }

void attn_res_norm(const States & st, const float * queries, int nq, float * out, const float * const * w, __nv_bfloat16 * const * y16, int n, int D,
                   float eps, float * scratch, cudaStream_t s) {
    if (n <= 0) return;
    if (D > kArnThreads * kArnPer || nq > 4) throw std::runtime_error("inkling2 attn_res_norm: D too large or nq > 4");
    NormOut no{};
    for (int i = 0; i < nq; ++i) { no.w[i] = w ? w[i] : nullptr; no.y[i] = y16 ? y16[i] : nullptr; }
    if (n <= kSmallN) {  // decode / verify block: split D over blocks, then the per-stream norms from the F32 out
        if (!scratch) throw std::runtime_error("inkling2 attn_res_norm: null scratch");
        // counters first at a fixed place (3 per token slot, whatever n), then the partials, then the attention result
        unsigned * cnt = reinterpret_cast<unsigned *>(scratch);
        float * part = scratch + 3 * kSmallN;
        bool need_norm = false;
        for (int i = 0; i < nq; ++i) need_norm = need_norm || no.y[i];
        // with no out buffer and norms requested, the attention result goes to the tail of the scratch
        float * dst = out ? out : (need_norm ? part + size_t(n) * kArnSplit * kMaxStates * 5 : nullptr);
        if (need_norm && !dst) throw std::runtime_error("inkling2 attn_res_norm: null out");
        // one launch: statistics, mix, norms
        for (int i = 0; i < nq; ++i) if (no.y[i] && !no.w[i]) throw std::runtime_error("inkling2 attn_res_norm: norm weight without w");
        attn_res_fused_k<<<dim3(kArnSplit, n), kArnSplitThreads, 0, s>>>(st, queries, nq, part, cnt, dst, no, n, D, eps);
        return;
    }
    switch (nq) {
        case 1: attn_res_norm_k<1><<<n, kArnThreads, 0, s>>>(st, queries, nq, out, no, n, D, eps); break;
        case 2: attn_res_norm_k<2><<<n, kArnThreads, 0, s>>>(st, queries, nq, out, no, n, D, eps); break;
        case 3: attn_res_norm_k<3><<<n, kArnThreads, 0, s>>>(st, queries, nq, out, no, n, D, eps); break;
        default: attn_res_norm_k<4><<<n, kArnThreads, 0, s>>>(st, queries, nq, out, no, n, D, eps); break;
    }
}

// split path: [n][kArnSplit][kMaxStates * 5] partials + n counters + up to 4 * n * D floats of attention output
int attn_res_wide_scratch_words(int n, int D) { return 3 * n + n * kArnSplit * kMaxStates * 5 + 4 * n * D; }
// rows whose kArnSplit blocks can all be resident at once (the fused kernel's blocks of a token wait for each other)
int attn_res_wide_rows() {
    static const int rows = [] {
        int dev = 0, sms = 0, per = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, attn_res_fused_k, kArnSplitThreads, 0) != cudaSuccess) { cudaGetLastError(); return kSmallN; }
        return std::max(kSmallN, std::min(kMaxWideRows, sms * per / kArnSplit));  // the stream runs one kernel at a time
    }();
    return rows;
}
void attn_res_norm_few(const States & st, const float * queries, int nq, float * out, const float * const * w, __nv_bfloat16 * const * y16, int n,
                       int D, float eps, float * scratch, cudaStream_t s, float * wide) {
    if (n <= kSmallN) { attn_res_norm(st, queries, nq, out, w, y16, n, D, eps, scratch, s); return; }
    if (!scratch || D > kArnThreads * kArnPer || nq > 4) throw std::runtime_error("inkling2 attn_res_norm_few: shape");
    // with the wide scratch: up to attn_res_wide_rows() rows a launch (counters 3 a row, then the partials)
    const int tile = wide ? attn_res_wide_rows() : kSmallN;
    unsigned * cnt = reinterpret_cast<unsigned *>(wide ? wide : scratch);
    float * part = wide ? wide + 3 * kMaxWideRows : scratch + 3 * kSmallN;
    for (int r0 = 0; r0 < n; r0 += tile) {
        const int nt = std::min(tile, n - r0);
        States t = st;
        for (int i = 0; i < st.count; ++i) t.s[i] = st.s[i] + size_t(r0) * D;
        NormOut no{};
        bool need_norm = false;
        for (int i = 0; i < nq; ++i) {
            no.w[i] = w ? w[i] : nullptr; no.y[i] = y16 && y16[i] ? y16[i] + size_t(r0) * D : nullptr;
            need_norm = need_norm || no.y[i];
            if (no.y[i] && !no.w[i]) throw std::runtime_error("inkling2 attn_res_norm_few: norm weight without w");
        }
        // out [nq][n][D] keeps its row stride n; without out the tile's result goes to the scratch tail as in attn_res_norm
        float * dst = out ? out + size_t(r0) * D : (need_norm ? part + size_t(nt) * kArnSplit * kMaxStates * 5 : nullptr);
        attn_res_fused_k<<<dim3(kArnSplit, nt), kArnSplitThreads, 0, s>>>(t, queries, nq, part, cnt, dst, no, out ? n : nt, D, eps);
    }
}
void attn_res_few(const States & st, const float * q, int nq, float * out, int n, int D, float * scratch, cudaStream_t s, float * wide) {
    attn_res_norm_few(st, q, nq, out, nullptr, nullptr, n, D, 0.0f, scratch, s, wide);
}

int attn_res_norm_scratch_words(int n, int D) {
    return n > 0 && n <= kSmallN ? 3 * kSmallN + n * kArnSplit * kMaxStates * 5 + 4 * n * D : 0;
}

void gemv_impl(const GemvSeg * segs, int nseg, int n, cudaStream_t s, bool allow_mma);
namespace { bool g_gemv_mma = true; }
void set_gemv_mma(bool on) { g_gemv_mma = on; }
void gemv(const GemvSeg * segs, int nseg, int n, cudaStream_t s) { gemv_impl(segs, nseg, n, s, g_gemv_mma); }
void gemv_rows(const GemvSeg * segs, int nseg, int n, cudaStream_t s) { gemv_impl(segs, nseg, n, s, false); }
// --np rows: mma_gemv_k over NT 8-token tiles in one launch; each k chunk's weights are loaded once and multiplied into
// every tile (a token's MMAs, k order and warp reduction as in mma_gemv_k: its sums are those of a 1 .. 8-token call)
template <int NT>
__global__ void __launch_bounds__(32 * kMmaGemvWarps) mma_gemv_wide_k(MmaGemvArgs a) {
    int si = 0;
#pragma unroll
    for (int k = 1; k < kMaxSegs; ++k) if (k < a.nseg && int(blockIdx.x) >= a.tile0[k]) si = k;
    const GemvSeg & sg = a.seg[si];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const int r0 = (int(blockIdx.x) - a.tile0[si]) * 16 + g, r1 = r0 + 8;
    const __nv_bfloat16 * w0 = sg.W + size_t(min(r0, sg.rows - 1)) * sg.K, * w1 = sg.W + size_t(min(r1, sg.rows - 1)) * sg.K;
    const __nv_bfloat16 * xr[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) xr[j] = 8 * j + g < a.n ? sg.x + size_t(8 * j + g) * sg.ldx : nullptr;
    const int nch = sg.K / 64, c0 = warp * nch / kMmaGemvWarps, c1 = (warp + 1) * nch / kMmaGemvWarps;
    float cc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) cc[j][0] = cc[j][1] = cc[j][2] = cc[j][3] = 0.0f;
    for (int c = c0; c < c1; ++c) {
        const uint4 * p0 = reinterpret_cast<const uint4 *>(w0 + 64 * c + 16 * t), * p1 = reinterpret_cast<const uint4 *>(w1 + 64 * c + 16 * t);
        const uint4 l0 = ld_stream(p0), l1 = ld_stream(p0 + 1), h0 = ld_stream(p1), h1 = ld_stream(p1 + 1);
        const uint32_t lo[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w}, hi[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
#pragma unroll
        for (int tile = 0; tile < NT; ++tile) {
            if (8 * tile >= a.n) break;
            uint32_t xb[8];
            load_x16(xr[tile], c, t, xb);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t af[4] = {lo[2 * j], hi[2 * j], lo[2 * j + 1], hi[2 * j + 1]};
                mma_bf16(cc[tile], af, xb[2 * j], xb[2 * j + 1]);
            }
        }
    }
    __shared__ float red[kMmaGemvWarps][32][4];
    for (int tile = 0; tile < NT; ++tile) {
        if (8 * tile >= a.n) break;
#pragma unroll
        for (int i = 0; i < 4; ++i) red[warp][lane][i] = cc[tile][i];
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v = red[0][lane][i];
#pragma unroll
                for (int w = 1; w < kMmaGemvWarps; ++w) v += red[w][lane][i];
                const int tok = 8 * tile + 2 * t + (i & 1), row = i < 2 ? r0 : r1;
                if (tok >= a.n || row >= sg.rows) continue;
                const size_t o = size_t(tok) * sg.ldy + row;
                if (sg.f32) static_cast<float *>(sg.y)[o] = v;
                else static_cast<__nv_bfloat16 *>(sg.y)[o] = __float2bfloat16(v);
            }
        }
        __syncthreads();
    }
}
bool gemv_wide(const GemvSeg * segs, int nseg, int n, cudaStream_t s) {
    if (n <= kSmallN || n > kMaxWideRows || nseg <= 0 || nseg > kMaxSegs || !g_gemv_mma) return false;
    for (int i = 0; i < nseg; ++i)
        if (segs[i].scale || segs[i].tq || segs[i].K % 64 || segs[i].ldx % 8 || reinterpret_cast<uintptr_t>(segs[i].W) % 16 ||
            reinterpret_cast<uintptr_t>(segs[i].x) % 16)
            return false;
    MmaGemvArgs m{};
    m.nseg = nseg; m.n = n;
    for (int i = 0; i < nseg; ++i) { m.seg[i] = segs[i]; m.tile0[i + 1] = m.tile0[i] + (segs[i].rows + 15) / 16; }
    const int nt = (n + 7) / 8;
    switch (nt) {
        case 2: mma_gemv_wide_k<2><<<m.tile0[nseg], 32 * kMmaGemvWarps, 0, s>>>(m); break;
        case 3: mma_gemv_wide_k<3><<<m.tile0[nseg], 32 * kMmaGemvWarps, 0, s>>>(m); break;
        case 4: mma_gemv_wide_k<4><<<m.tile0[nseg], 32 * kMmaGemvWarps, 0, s>>>(m); break;
        case 5: case 6: mma_gemv_wide_k<6><<<m.tile0[nseg], 32 * kMmaGemvWarps, 0, s>>>(m); break;
        default: mma_gemv_wide_k<8><<<m.tile0[nseg], 32 * kMmaGemvWarps, 0, s>>>(m); break;
    }
    return true;
}
void gemv_impl(const GemvSeg * segs, int nseg, int n, cudaStream_t s, bool allow_mma) {
    if (n <= 0 || nseg <= 0) return;
    if (n > kSmallN || nseg > kMaxSegs) throw std::runtime_error("inkling2 gemv: too many tokens / segments");
    // BF16 rows: tensor cores (gemv_rows: the LM head, whose bounded greedy rescoring sums like gemv_k<1>)
    bool mma = allow_mma;
    for (int i = 0; i < nseg; ++i)
        mma = mma && !segs[i].scale && segs[i].K % 64 == 0 && segs[i].ldx % 8 == 0 &&
              reinterpret_cast<uintptr_t>(segs[i].W) % 16 == 0 && reinterpret_cast<uintptr_t>(segs[i].x) % 16 == 0;
    if (mma) {
        MmaGemvArgs m{};
        m.nseg = nseg; m.n = n;
        for (int i = 0; i < nseg; ++i) { m.seg[i] = segs[i]; m.tile0[i + 1] = m.tile0[i] + (segs[i].rows + 15) / 16; }
        mma_gemv_k<<<m.tile0[nseg], 32 * kMmaGemvWarps, 0, s>>>(m);
        return;
    }
    GemvArgs a{};
    a.nseg = nseg;
    for (int i = 0; i < nseg; ++i) {
        if (segs[i].K % (segs[i].scale ? 16 : 8)) throw std::runtime_error("inkling2 gemv: K % 8 (INT8: % 16)");
        a.seg[i] = segs[i];
        a.warp0[i + 1] = a.warp0[i] + (segs[i].rows + 1) / 2;
    }
    const int blocks = (a.warp0[nseg] + 7) / 8;
    switch (n) {
        case 1: gemv_k<1><<<blocks, 256, 0, s>>>(a); break;
        case 2: gemv_k<2><<<blocks, 256, 0, s>>>(a); break;
        case 3: gemv_k<3><<<blocks, 256, 0, s>>>(a); break;
        case 4: gemv_k<4><<<blocks, 256, 0, s>>>(a); break;
        case 5: gemv_k<5><<<blocks, 256, 0, s>>>(a); break;
        case 6: gemv_k<6><<<blocks, 256, 0, s>>>(a); break;
        case 7: gemv_k<7><<<blocks, 256, 0, s>>>(a); break;
        default: gemv_k<8><<<blocks, 256, 0, s>>>(a); break;
    }
}
// state = the last 3 of (snap's 3 inputs, then hist[0 .. keep - 1]), per channel
__global__ void conv_rollback_k(const float * snap, const __nv_bfloat16 * hist, float * state, int keep, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int j = 0; j < 3; ++j) {
        const int i = keep - 3 + j;  // index into hist; negative: into the snapshot
        v[j] = i >= 0 ? __bfloat162float(hist[size_t(i) * C + c]) : snap[c * 3 + 3 + i];
    }
    state[c * 3] = v[0]; state[c * 3 + 1] = v[1]; state[c * 3 + 2] = v[2];
}
void conv_rollback(const float * snap, const __nv_bfloat16 * hist, float * state, int keep, int C, cudaStream_t s) {
    conv_rollback_k<<<(C + 255) / 256, 256, 0, s>>>(snap, hist, state, keep, C);
}
__global__ void count_routes_k(const int * ids, int A, int * counts) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a < A && ids[a] >= 0) atomicAdd(counts + ids[a], 1);
}
void count_routes(const int * ids, int A, int * counts, cudaStream_t s) {
    if (A > 0) count_routes_k<<<(A + 255) / 256, 256, 0, s>>>(ids, A, counts);
}

bool expert_mma_ok(const ExpertMat & g, const ExpertMat & d, int I, int D) {
    const bool tqt = g.fmt >= 3 && g.fmt <= 5;  // one 32-column segment per thread, a chunk = one 128-column scale block
    return (g.fmt == 1 || g.fmt == 2 || (tqt && kMmaGuCpt == 32 && kMmaDnCpt == 32)) && d.fmt == g.fmt && D % (4 * kMmaGuCpt) == 0 &&
           I % (4 * kMmaDnCpt) == 0 && I % 16 == 0 && D % 16 == 0;
}
void expert_mma_groups(const int * ids, int A, int * groups, cudaStream_t s) {
    if (A > kMaxAssign) throw std::runtime_error("inkling2 expert_mma: block too wide");
    dedup_groups_k<<<1, kMaxAssign, 0, s>>>(ids, A, groups);
}
// --np rows: the groups of A <= kMaxWideAssign assignments, members of one expert in assignment order, kMaxMembers a group
// (an expert with more members gets several groups); the gate / up / down kernels then run unchanged
__global__ void __launch_bounds__(kMaxWideAssign) dedup_groups_wide_k(const int * ids, int A, int * groups) {
    const int a = threadIdx.x;
    __shared__ int ng[kMaxWideAssign];
    const int e = a < A ? ids[a] : -1;
    bool lead = a < A;
    for (int b = 0; lead && b < a; ++b) if (ids[b] == e) lead = false;
    int cnt = 0;
    if (lead) for (int b = a; b < A; ++b) cnt += ids[b] == e;
    ng[a] = lead ? (cnt + kMaxMembers - 1) / kMaxMembers : 0;
    __syncthreads();
    if (lead) {
        int g = 0;
        for (int b = 0; b < a; ++b) g += ng[b];
        int k = 0;
        for (int b = a; b < A; ++b) {
            if (ids[b] != e) continue;
            int * gr = groups + 1 + (g + k / kMaxMembers) * (1 + kMaxMembers);
            gr[1 + k % kMaxMembers] = b;
            ++k;
            gr[0] = (k - 1) % kMaxMembers + 1;
        }
    }
    __syncthreads();
    if (a == 0) { int c = 0; for (int b = 0; b < A; ++b) c += ng[b]; groups[0] = c; }
}
void expert_mma_wide(const ExpertMat & g, const ExpertMat & u, const ExpertMat & d, int I, int D, const __nv_bfloat16 * x, const int * ids, const float * wts,
                     int * groups, __nv_bfloat16 * act, __nv_bfloat16 * yd, __nv_bfloat16 * out, int n, int topk, float gc, float uc, cudaStream_t s,
                     __half * xh, __half * acth) {
    if (n <= kSmallN) { expert_mma(g, u, d, I, D, x, ids, wts, groups, act, yd, out, n, topk, gc, uc, s, xh, acth); return; }
    const int A = n * topk;
    if (!expert_mma_ok(g, d, I, D) || A > kMaxWideAssign) throw std::runtime_error("inkling2 expert_mma_wide: format / shape");
    const bool tqt = fmt_tqt(g.fmt);
    if (tqt && (!xh || !acth)) throw std::runtime_error("inkling2 expert_mma_wide: TQT needs the rotated activation scratch");
    const __nv_bfloat16 * xin = x, * ain = act;
    if (tqt) {
        rotate_h(x, xh, D, n, s);
        xin = reinterpret_cast<const __nv_bfloat16 *>(xh);
        ain = reinterpret_cast<const __nv_bfloat16 *>(acth);
    }
    dedup_groups_wide_k<<<1, kMaxWideAssign, 0, s>>>(ids, A, groups);
    expert_mma_gate_up(g, u, I, D, xin, ids, groups, act, A, topk, gc, uc, s);
    if (tqt) rotate_h(act, acth, I, A, s);
    expert_mma_down(d, D, I, ain, ids, groups, yd, A, s);
    moe_combine(yd, wts, out, n, D, topk, s);
}
void quantize_rows_i8(const __nv_bfloat16 * w, int8_t * q, float * scale, int rows, int K, cudaStream_t s) {
    if (rows > 0) quantize_rows_i8_k<<<(rows + 7) / 8, 256, 0, s>>>(w, q, scale, rows, K);
}
void dequant_rows_i8(const int8_t * q, const float * scale, __nv_bfloat16 * w, int rows, int K, cudaStream_t s) {
    const size_t n = size_t(rows) * K;
    if (n) dequant_rows_i8_k<<<grid_of(n), 256, 0, s>>>(q, scale, w, n, K);
}
void rotate_h(const __nv_bfloat16 * x, __half * xh, int k, int ncols, cudaStream_t s) {
    if (ncols > 0 && k > 0) rotate_h_k<<<dim3((k / 128 + 7) / 8, ncols), 256, 0, s>>>(x, xh, k);
}
void route_topk(const float * logits, const float * bias, int * ids, float * wts, int n, int E, int topk, float scale, cudaStream_t s, int * counts) {
    if (n <= 0) return;
    if (E > 256 || topk > 32) throw std::runtime_error("inkling2 route_topk: E > 256 or topk > 32");
    route_topk_k<<<n, 32, 0, s>>>(logits, bias, ids, wts, E, topk, scale, counts);
}
// one block of 128 per KV head: its k and v channels' convolutions over the n tokens, then kv_finish of each token
__global__ void __launch_bounds__(128) conv_kv_k(ConvKvA a, int n) {
    __shared__ float sm[8];
    const Blk b = blk_of_launch();
    for (int s2 = 0; s2 < 2; ++s2) {
        if (a.dyn[s2]) { const auto & d = a.d[s2]; conv_dynamic_body(b, d.x, d.stat, d.dyn, d.state, d.y16, d.n, d.C, d.hist); }
        else { const auto & c = a.s[s2]; conv_static_body(b, c.x, c.w, c.state, c.y32, c.y16, c.n, c.C, c.add, c.round_sum != 0, c.hist); }
    }
    const auto & k = a.kv;
    for (int t = 0; t < n; ++t) {
        kv_finish_body(Blk{t * k.kvheads + b.x, 0, 0, b.t, 128, 0}, k.k, k.v, k.kc, k.vc, k.kvheads, k.clip, k.eps, k.dpos, k.ring, sm);
        __syncthreads();  // sm is reused by the next token
    }
}
void conv_kv_finish(const ConvKvA & a, int n, cudaStream_t s) {
    if (n <= 0) return;
    if (n > kSmallN || a.s[0].C != a.kv.kvheads * 128) throw std::runtime_error("inkling2 conv_kv_finish: shape");
    conv_kv_k<<<a.kv.kvheads, 128, 0, s>>>(a, n);
}

namespace {
__device__ __forceinline__ void * const * row_tab(const Rows & r, int i) { return r.tab + (size_t(r.rseq[i]) * r.visits + r.visit) * kRowTab; }
}  // namespace
// block (kv head, row): conv_kv_k's body for one token of the row's sequence
__global__ void __launch_bounds__(128) conv_kv_rows_k(ConvKvA a, Rows r) {
    __shared__ float sm[8];
    const int i = blockIdx.y;
    void * const * p = row_tab(r, i);
    const Blk b{int(blockIdx.x), 0, 0, int(threadIdx.x), int(blockDim.x), 0};
    const int C = a.s[0].C, heads4 = (C / 128) * 4;
    const size_t o = size_t(i) * C;
    for (int s2 = 0; s2 < 2; ++s2) {
        float * st = static_cast<float *>(p[2 + s2]);
        if (a.dyn[s2]) { const auto & d = a.d[s2]; conv_dynamic_body(b, d.x + o, d.stat, d.dyn + size_t(i) * heads4, st, d.y16 + o, 1, C, nullptr); }
        else { const auto & c = a.s[s2]; conv_static_body(b, c.x + o, c.w, st, c.y32 ? c.y32 + o : nullptr, c.y16 ? c.y16 + o : nullptr, 1, C,
                                                          c.add ? c.add + o : nullptr, c.round_sum != 0, nullptr); }
    }
    const auto & k = a.kv;
    __shared__ int phys;  // the pool row of this position
    if (threadIdx.x == 0) {
        const int pos = r.rpos[i], lr = r.ring ? pos % r.ring : pos;
        phys = static_cast<const int *>(p[0])[lr / kPageRows] * kPageRows + lr % kPageRows;
    }
    __syncthreads();
    kv_finish_body(b, k.k + o, k.v + o, r.kpool, r.vpool, k.kvheads, k.clip, k.eps, &phys, 0, sm);
}
__global__ void __launch_bounds__(128) copy_kv_rows_k(const __nv_bfloat16 * sk, const __nv_bfloat16 * sv, __nv_bfloat16 * dk, __nv_bfloat16 * dv,
                                                      const int2 * map, int row_elems) {
    const int2 m = map[blockIdx.x];
    const uint4 * a = reinterpret_cast<const uint4 *>(sk + size_t(m.x) * row_elems), * b = reinterpret_cast<const uint4 *>(sv + size_t(m.x) * row_elems);
    uint4 * c = reinterpret_cast<uint4 *>(dk + size_t(m.y) * row_elems), * d = reinterpret_cast<uint4 *>(dv + size_t(m.y) * row_elems);
    for (int j = threadIdx.x; j < row_elems / 8; j += blockDim.x) { c[j] = a[j]; d[j] = b[j]; }
}
void copy_kv_rows(const __nv_bfloat16 * sk, const __nv_bfloat16 * sv, __nv_bfloat16 * dk, __nv_bfloat16 * dv, const int2 * map, int m, int row_elems,
                  cudaStream_t s) {
    if (row_elems % 8) throw std::runtime_error("inkling2 copy_kv_rows: row");
    if (m > 0) copy_kv_rows_k<<<m, 128, 0, s>>>(sk, sv, dk, dv, map, row_elems);
}
void conv_kv_finish_rows(const ConvKvA & a, const Rows & r, int n, cudaStream_t s) {
    if (n <= 0) return;
    if (a.s[0].C != a.kv.kvheads * 128) throw std::runtime_error("inkling2 conv_kv_finish_rows: shape");
    conv_kv_rows_k<<<dim3(a.kv.kvheads, n), 128, 0, s>>>(a, r);
}
__global__ void conv_static_rows_k(const __nv_bfloat16 * x, const float * w, Rows r, int which, float * y32, __nv_bfloat16 * y16, int C,
                                   const float * add, bool round_sum) {
    const int i = blockIdx.y;
    const size_t o = size_t(i) * C;
    conv_static_body(Blk{int(blockIdx.x), 0, 0, int(threadIdx.x), int(blockDim.x), 0}, x + o, w, static_cast<float *>(row_tab(r, i)[2 + which]),
                     y32 ? y32 + o : nullptr, y16 ? y16 + o : nullptr, 1, C, add ? add + o : nullptr, round_sum, nullptr);
}
void conv_static_rows(const __nv_bfloat16 * x, const float * w, const Rows & r, int which, float * y32, __nv_bfloat16 * y16, int n, int C,
                      const float * add, bool round_sum, cudaStream_t s) {
    if (n > 0) conv_static_rows_k<<<dim3((C + 255) / 256, n), 256, 0, s>>>(x, w, r, which, y32, y16, C, add, round_sum);
}

void head_bound_build(const __nv_bfloat16 * w, const int8_t * q, const float * scale, float * bound, int rows, int K, cudaStream_t s) {
    if (rows > 0) head_bound_k<<<(rows + 7) / 8, 256, 0, s>>>(w, q, scale, bound, rows, K);
}
void head_greedy(const HeadBound & h, const __nv_bfloat16 * x, int n, float cap, float * approx, unsigned long long * cells, int * token, int * token2,
                 cudaStream_t s) {
    if (h.K % 16 || h.V > h.rows || n < 1 || n > kSmallN) throw std::runtime_error("inkling2 head_greedy: shape");
    const GemvSeg sg{reinterpret_cast<const __nv_bfloat16 *>(h.q), x, approx, h.V, h.K, h.K, h.V, 1, h.scale};
    gemv(&sg, 1, n, s);  // the INT8 copy read once for the n rows
    for (int i = 0; i < n; ++i) {
        argmax_cell_k<<<160, 256, 0, s>>>(approx + size_t(i) * h.V, size_t(h.V), cells);
        head_select_k<<<(h.V + 7) / 8, 256, 0, s>>>(h.w, approx + size_t(i) * h.V, h.bound, x + size_t(i) * h.K, h.V, h.K, cap, cells);
        argmax_take_k<<<1, 1, 0, s>>>(cells, 1, token + i, token2 ? token2 + i : nullptr);
    }
}
// ---- sampling candidates (--np): per row r with temps[r] > 0, every token whose softcapped logit can be within
// kSampleWindow * temperature of the best one (from the INT8 scores and their bounds), then their exact softcapped
// logits (BF16 row, bf16_row_dot, bf16, softcap: the values of the full logits row) ----
__global__ void __launch_bounds__(256) head_norm_k(const __nv_bfloat16 * x, int K, float * nx) {
    __shared__ float sh[8];
    x += size_t(blockIdx.x) * K;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < K; c += 256) { const float v = __bfloat162float(x[c]); ss = fmaf(v, v, ss); }
    const float t = block_sum(ss, sh, blk_of_launch());
    if (threadIdx.x == 0) nx[blockIdx.x] = sqrtf(t) * (1.0f + 1e-5f);
}
// per row: thr[0] = the window's raw floor (from the best token's lower bound), lo / hi of the search for the raw
// value with at least topk[r] lower bounds above it (the topk-th exact logit is at least that high)
__device__ __forceinline__ float sample_lower(const float * a, const float * bound, float n, int v) { return a[v] - n * bound[v]; }
__global__ void sample_init_k(const float * approx, const float * bound, const float * nx, const int * best, const float * temps, int V, float cap,
                              float * st) {
    const int r = threadIdx.x + blockIdx.x * blockDim.x;
    if (r >= int(gridDim.x * blockDim.x)) return;
    float * q = st + size_t(r) * 4;  // floor, lo, hi, threshold
    const float T = temps[r];
    if (T <= 0.0f) { q[0] = q[1] = q[2] = q[3] = INFINITY; return; }
    const float lo = sample_lower(approx + size_t(r) * V, bound, nx[r], best[r]);
    // a token can enter the window only if its softcapped logit reaches softcap(lo) - window, i.e. its raw logit reaches
    // the inverse softcap of that (padded for BF16 rounding)
    const float target = softcap1(lo - (fabsf(lo) + 1.0f) * (1.0f / 64.0f), cap) - kSampleWindow * T;
    const float f = target <= -cap * 0.999f ? -INFINITY : cap * atanhf(target / cap) - (fabsf(target) + 1.0f) * (1.0f / 64.0f);
    q[0] = f; q[1] = f; q[2] = lo; q[3] = f;
}
__global__ void __launch_bounds__(256) sample_count_k(const float * approx, const float * bound, const float * nx, int V, const float * st, int * cnt) {
    const int r = blockIdx.y, v = blockIdx.x * 256 + threadIdx.x;
    const float t = st[size_t(r) * 4 + 3];
    int c = v < V && t != INFINITY && sample_lower(approx + size_t(r) * V, bound, nx[r], v) >= t;
    c = __syncthreads_count(c);
    if (threadIdx.x == 0 && c) atomicAdd(cnt + r, c);
}
// after a count at threshold t: rows with at least topk lower bounds above t move lo up, else hi down; the next probe
__global__ void sample_step_k(float * st, int * cnt, const int * topk, int n, bool last) {
    const int r = threadIdx.x;
    if (r >= n) return;
    float * q = st + size_t(r) * 4;
    if (q[3] != INFINITY) {
        if (cnt[r] >= topk[r]) q[1] = q[3]; else q[2] = q[3];
        q[3] = last ? q[1] : 0.5f * (q[1] + q[2]);
    }
    cnt[r] = 0;
}
__global__ void __launch_bounds__(256) sample_cand_k(const float * approx, const float * bound, const float * nx, const float * st, int V, int ncap, int * idx,
                                                     int * cnt) {
    const int r = blockIdx.y, v = blockIdx.x * 256 + threadIdx.x;
    const float t = st[size_t(r) * 4 + 3];
    if (t == INFINITY || v >= V) return;
    approx += size_t(r) * V;
    const float floor_ = t - (fabsf(t) + 1.0f) * (1.0f / 64.0f);  // BF16 rounding of the exact values: ties at the boundary
    if (approx[v] + nx[r] * bound[v] + 1e-5f >= floor_) {
        const int p = atomicAdd(cnt + r, 1);
        if (p < ncap) idx[size_t(r) * ncap + p] = v;
    }
}
__global__ void __launch_bounds__(256) sample_rescore_k(const __nv_bfloat16 * w, const __nv_bfloat16 * x, const int * idx, const int * cnt, int K, int ncap,
                                                        float cap, float * val) {
    const int r = blockIdx.y, j = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (j >= min(cnt[r], ncap)) return;
    const int v = idx[size_t(r) * ncap + j];
    const float d = bf16_row_dot(w + size_t(v) * K, x + size_t(r) * K, K, lane);
    if (lane == 0) val[size_t(r) * ncap + j] = softcap1(__bfloat162float(__float2bfloat16(d)), cap);
}
void sample_candidates(const HeadBound & h, const __nv_bfloat16 * x, int n, float cap, const float * approx, const int * best, const float * temps,
                       const int * topk, float * nx, float * st, int ncap, int * idx, int * cnt, float * val, cudaStream_t s) {
    if (n < 1) return;
    if (n > 1024) throw std::runtime_error("inkling2 sample_candidates: rows");
    if (cudaMemsetAsync(cnt, 0, size_t(n) * 4, s) != cudaSuccess) throw std::runtime_error("inkling2 sample_candidates: memset");
    head_norm_k<<<n, 256, 0, s>>>(x, h.K, nx);
    sample_init_k<<<n, 1, 0, s>>>(approx, h.bound, nx, best, temps, h.V, cap, st);
    // the threshold: the window's floor, raised (bisection on the raw value) while at least topk tokens stay above it
    const dim3 g((h.V + 255) / 256, n);
    for (int it = 0; it < kSampleSearch; ++it) {
        sample_count_k<<<g, 256, 0, s>>>(approx, h.bound, nx, h.V, st, cnt);
        sample_step_k<<<1, n, 0, s>>>(st, cnt, topk, n, it + 1 == kSampleSearch);
    }
    sample_cand_k<<<g, 256, 0, s>>>(approx, h.bound, nx, st, h.V, ncap, idx, cnt);
    sample_rescore_k<<<dim3((ncap + 7) / 8, n), 256, 0, s>>>(h.w, x, idx, cnt, h.K, ncap, cap, val);
}
void head_greedy_rows(const HeadBound & h, const __nv_bfloat16 * x, int n, float cap, float * approx, unsigned long long * cells, int * token,
                      cudaStream_t s) {
    if (h.K % 16 || h.V > h.rows || n < 1) throw std::runtime_error("inkling2 head_greedy_rows: shape");
    for (int r0 = 0; r0 < n; r0 += kSmallN) {  // the INT8 copy once per 8 rows, each row's sums as in head_greedy
        const GemvSeg sg{reinterpret_cast<const __nv_bfloat16 *>(h.q), x + size_t(r0) * h.K, approx + size_t(r0) * h.V, h.V, h.K, h.K, h.V, 1, h.scale};
        gemv(&sg, 1, std::min(kSmallN, n - r0), s);
    }
    argmax_cell_k<<<dim3(160, n), 256, 0, s>>>(approx, size_t(h.V), cells);
    head_select_k<<<dim3((h.V + 7) / 8, n), 256, 0, s>>>(h.w, approx, h.bound, x, h.V, h.K, cap, cells);
    argmax_take_k<<<n, 1, 0, s>>>(cells, 1, token, nullptr);
}
void argmax_greedy(const float * x, size_t n, unsigned long long * cells, int * token, int * token2, cudaStream_t s) {
    argmax_cell_k<<<160, 256, 0, s>>>(x, n, cells);
    argmax_take_k<<<1, 1, 0, s>>>(cells, 0, token, token2);
}
}  // namespace tqllm_cuda::inkling2
