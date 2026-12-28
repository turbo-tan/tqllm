#pragma once
// moe_window.cuh: routed-expert matvec on X3 banks with the window GEMV. One part per (token, slot): the build
// kernel reads the routing ids on the device and writes one XwMoeList per codec of the bank (an EXL3 pack mixes K
// per expert), then each codec runs the three window launches over its list read from device memory. The k split
// depends on the expert shape only, so a token's output is the same at every batch size.
#include "common.cuh"  // set_dyn_smem
#include "gemv_window.cuh"
#include "codec_mul1.cuh"

namespace tqllm {
namespace x3 {

// Routed-expert list builder for n == 1 decode: parallel across up to XW_DEDUP_THREADS (128) threads so bank lookups
// and list writes run in one wave while preserving exact slot order (and gate before up on shared codecs when Pair).
constexpr int XW_DEDUP_THREADS = 128;   // >= XW_MOE_MAX_PARTS slots

template <bool Pair>
static __global__ void xw_moe_build_k(const int* __restrict__ ids, int count, int topk, bool per_slot_input,
                                      XwBank bankA, XwBank bankB, int rows, int cols, int kparts, int ncodec,
                                      const half* __restrict__ x, half* A, float* P, XwMoeList* lists) {
    constexpr int kMaxC = Pair ? (XW_MOE_MAX_PARTS / 2) : XW_MOE_MAX_PARTS;
    __shared__ int s_c0[kMaxC];
    __shared__ int s_c1[Pair ? kMaxC : 1];
    __shared__ int s_fault;
    const int t = threadIdx.x;
    if (t == 0) s_fault = 0;
    __syncthreads();
    XwExpert ex0{}, ex1{};
    int c0 = -1, c1 = -1;
    if (t < count) {
        const int id = ids[t];
        if (id >= 0) {
            ex0 = bankA.load_slot(id, &s_fault);
            c0 = ex0.codec;
            if constexpr (Pair) {
                ex1 = bankB.load_slot(id, &s_fault);
                c1 = ex1.codec;
            }
        }
        s_c0[t] = c0;
        if constexpr (Pair) s_c1[t] = c1;
    }
    __syncthreads();
    if (t == 0 && s_fault) {
        if (bankA.fault) *bankA.fault = s_fault;
        if constexpr (Pair) {
            if (bankB.fault && bankB.fault != bankA.fault) *bankB.fault = s_fault;
        }
    }
    const int items = (rows / XwGeom::COLS) * kparts;
    for (int c = t; c < ncodec; c += XW_DEDUP_THREADS) {
        int cnt = 0;
        for (int s = 0; s < count; ++s) {
            cnt += (s_c0[s] == c);
            if constexpr (Pair) cnt += (s_c1[s] == c);
        }
        lists[c].count = cnt;
        lists[c].cols = cols;
        lists[c].n = 1;
        lists[c].items = cnt * items;
        lists[c].total_nv = cnt;
    }
    if (t < count && c0 >= 0) {
        int p0 = 0, p1 = 0;
        for (int s = 0; s < t; ++s) {
            p0 += (s_c0[s] == c0);
            if constexpr (Pair) {
                p0 += (s_c1[s] == c0);
                p1 += (s_c1[s] == c1) + (s_c0[s] == c1);
            }
        }
        if constexpr (Pair) p1 += (c0 == c1);
        const half* xt = x + (size_t) ((!Pair && per_slot_input) ? t : t / topk) * cols;
        auto emit = [&](int m, const XwExpert& e, int codec, int pos) {
            XwPart& p = lists[codec].p[pos];
            p.B = e.B; p.suh = e.suh; p.svh = e.svh;
            p.rows = rows; p.kparts = kparts; p.item0 = pos * items; p.out_off = t * rows;
            p.x = xt;
            const size_t slot_idx = Pair ? (size_t) (2 * t + m) : (size_t) t;
            p.A = A + slot_idx * (size_t) cols;
            p.P = P + slot_idx * (size_t) kparts * (size_t) rows;
            p.gsrc = nullptr; p.nv = 1; p.sdiv = m;
            p.aidx = nullptr; p.xaidx = nullptr;
        };
        emit(0, ex0, c0, p0);
        if constexpr (Pair) emit(1, ex1, c1, p1);
    }
}

// Verify blocks (n > 1 tokens): one part per distinct expert, packed to only its active columns `p.nv` (1..n; the
// window GEMV's column result does not depend on column count), so an expert routed by several tokens is read once and
// light experts only stage/reduce their active columns. The inverse maps `aidx[0..nv-1]` and `xaidx[0..nv-1]` let
// had_in read token/assignment rows straight from x and the out launch write y[a][rows] directly: no staged input, no
// part scratch, no unslot. Slots are written in slot order, so a token routing the same expert twice still lands on its
// last assignment.

struct XwDedupPlan {
    int ids[XW_MOE_MAX_PARTS];
    int u[XW_MOE_MAX_PARTS];
    int first[XW_MOE_MAX_PARTS];
    int codec0[XW_MOE_MAX_PARTS];    // the slot's expert in bank0 / bank1 (bank1: the up half of a pair)
    int codec1[XW_MOE_MAX_PARTS];
    int pos0[XW_MOE_MAX_PARTS];
    int pos1[XW_MOE_MAX_PARTS];
    int nv[XW_MOE_MAX_PARTS];
    int col0[XW_MOE_MAX_PARTS];
    int aindex[XW_MOE_MAX_PARTS * XW_MAX_N];
    int groups;
};

// Pair == false: one bank (the down projection), one part per distinct expert. With Pair == true, gate and up append
// two parts per expert to the codec lists (the same codec for both whenever the banks are pairable), so a part's slot
// counts both halves of every earlier expert. Everything below is shared-memory ALU over at most 128 slots.
template <bool Pair>
__device__ __forceinline__ void xw_dedup_plan(const int* __restrict__ ids, int n, int topk,
                                              XwBank bank0, XwBank bank1, bool per_slot_input,
                                              int* aindex, int* s_fault, XwExpert& ex0, XwExpert& ex1,
                                              XwDedupPlan& pl) {
    const int t = threadIdx.x, slots = n * topk;
    if (t == 0) *s_fault = 0;
    if (t < slots) pl.ids[t] = ids[t];
    __syncthreads();
    if (t < slots) {
        const int e = pl.ids[t];
        int f = e >= 0;   // id -1 (another launch's assignment): no part, no aindex entry, nothing written
        for (int s = 0; s < t; ++s) f &= (pl.ids[s] != e);
        pl.first[t] = f;
    }
    __syncthreads();
    if (t < slots) {
        const int e = pl.ids[t];
        int rank = 0, seen = 0;
        for (int s = 0; s < t; ++s)
            if (pl.first[s]) { if (pl.ids[s] == e) seen = rank; ++rank; }
        pl.u[t] = pl.first[t] ? rank : seen;
        if (pl.first[t]) {
            ex0 = bank0.load_slot(e, s_fault);
            pl.codec0[t] = ex0.codec;
            if constexpr (Pair) {
                ex1 = bank1.load_slot(e, s_fault);
                pl.codec1[t] = ex1.codec;
            } else {
                pl.codec1[t] = ex0.codec;
            }
        } else {
            pl.codec0[t] = -1;
            pl.codec1[t] = -1;
        }
    }
    __syncthreads();
    if (t == 0 && *s_fault) {
        if (bank0.fault) *bank0.fault = *s_fault;
        if constexpr (Pair) {
            if (bank1.fault && bank1.fault != bank0.fault) *bank1.fault = *s_fault;
        }
    }
    if (t < slots && pl.first[t]) {
        const int c0 = pl.codec0[t], c1 = pl.codec1[t];
        int p0 = 0, p1 = 0;
        for (int s = 0; s < t; ++s) {
            if (!pl.first[s]) continue;
            p0 += (pl.codec0[s] == c0);
            if constexpr (Pair) {
                p0 += (pl.codec1[s] == c0);
                p1 += (pl.codec1[s] == c1) + (pl.codec0[s] == c1);
            }
        }
        // the up part of a pair follows the gate part of the same expert in the list when they share a codec
        pl.pos0[t] = p0; pl.pos1[t] = p1 + (Pair && c0 == c1);
    }
    for (int i = t; i < slots * n; i += XW_DEDUP_THREADS) pl.aindex[i] = -1;
    __syncthreads();
    if (t == 0) {
        int g = 0;
        for (int s = 0; s < slots; ++s) g += pl.first[s];
        pl.groups = g;
        for (int a = 0; a < slots; ++a) if (pl.ids[a] >= 0) pl.aindex[pl.u[a] * n + a / topk] = a;
    }
    __syncthreads();
    if (t < pl.groups) {
        int cnt = 0;
        for (int k = 0; k < n; ++k) cnt += (pl.aindex[t * n + k] >= 0);
        pl.nv[t] = cnt;
    }
    __syncthreads();
    if (t < pl.groups) {
        int c0 = 0;
        for (int j = 0; j < t; ++j) c0 += pl.nv[j];
        pl.col0[t] = c0;
        int* a_dst = aindex + c0;
        int* x_dst = aindex + slots + c0;
        int w = 0;
        for (int k = 0; k < n; ++k) {
            const int a = pl.aindex[t * n + k];
            if (a >= 0) {
                a_dst[w] = a;
                x_dst[w] = per_slot_input ? a : k;
                ++w;
            }
        }
    }
    __syncthreads();
}

// Verify blocks (n > 1): one part per distinct expert (Pair == false) or per (expert, matrix) pair (Pair == true),
// packed to active columns `nv` and writing independently to ya (sdiv == 0) and yb (sdiv == 1).
template <bool Pair>
static __global__ void xw_moe_build_dedup_k(const int* __restrict__ ids, int n, int topk,
                                            XwBank bankA, XwBank bankB,
                                            int rows, int cols, int kparts, int ncodec, const half* __restrict__ x,
                                            bool per_slot_input, half* A, float* P, int* aindex, XwMoeList* lists) {
    __shared__ XwDedupPlan pl;
    __shared__ int s_fault;
    XwExpert ex0{}, ex1{};
    xw_dedup_plan<Pair>(ids, n, topk, bankA, bankB, per_slot_input, aindex, &s_fault, ex0, ex1, pl);
    const int slots = n * topk, items = (rows / XwGeom::COLS) * kparts;
    for (int c = threadIdx.x; c < ncodec; c += XW_DEDUP_THREADS) {
        int cnt = 0, tnv = 0;
        for (int s = 0; s < slots; ++s) {
            if (!pl.first[s]) continue;
            int mult = (pl.codec0[s] == c);
            if constexpr (Pair) mult += (pl.codec1[s] == c);
            if (mult) {
                cnt += mult;
                tnv += mult * pl.nv[pl.u[s]];
            }
        }
        lists[c].count = cnt; lists[c].cols = cols; lists[c].n = n; lists[c].items = cnt * items; lists[c].total_nv = tnv;
    }
    if (threadIdx.x < slots && pl.first[threadIdx.x]) {
        const int u = pl.u[threadIdx.x];
        const int nv = pl.nv[u], col0 = pl.col0[u];
        auto emit = [&](int m, const XwExpert& w, int codec, int pos) {
            XwPart& p = lists[codec].p[pos];
            p.B = w.B; p.suh = w.suh; p.svh = w.svh;
            p.rows = rows; p.kparts = kparts; p.item0 = pos * items; p.out_off = 0;
            p.x = x;
            const size_t base_col = Pair ? ((size_t) (2 * col0) + (size_t) (m ? nv : 0)) : (size_t) col0;
            p.A = A + base_col * (size_t) cols;
            p.P = P + base_col * (size_t) kparts * (size_t) rows;
            p.gsrc = nullptr; p.nv = nv; p.sdiv = m;
            p.aidx = aindex + col0;
            p.xaidx = aindex + slots + col0;
        };
        emit(0, ex0, pl.codec0[threadIdx.x], pl.pos0[threadIdx.x]);
        if constexpr (Pair) emit(1, ex1, pl.codec1[threadIdx.x], pl.pos1[threadIdx.x]);
    }
}

// Device-built routed-expert lists driven by an external dedup map `dmap` [groups][XW_DMAP_STRIDE]:
// rec[0] = slot (< 0 skipped), rec[1] = cnt (1..XW_DMAP_COLS, <= 0 skipped),
// rec[2 .. 2+cnt-1] = input row indices (xaidx), rec[10 .. 10+cnt-1] = output row indices (aidx).
// Each active group emits 1 part (Pair == false) or 2 parts (Pair == true, writing ya / yb via sdiv),
// tightly packing A / P by prefix-sum of `nv` with zero staging of `dmap` indices.
template <bool Pair>
static __global__ void xw_dmap_build_k(const int* __restrict__ dmap, int groups,
                                       XwBank bank0, XwBank bank1,
                                       int rows, int cols, int kparts, int ncodec,
                                       const half* __restrict__ x,
                                       half* A, float* P, XwMoeList* lists) {
    constexpr int kMaxG = Pair ? (XW_MOE_MAX_PARTS / 2) : XW_MOE_MAX_PARTS;
    __shared__ int s_nv[kMaxG];
    __shared__ int s_c0[kMaxG];
    __shared__ int s_c1[Pair ? kMaxG : 1];
    __shared__ int s_fault;
    const int t = threadIdx.x;
    if (t == 0) s_fault = 0;
    __syncthreads();
    XwExpert ex0{}, ex1{};
    int nv = 0, c0 = -1, c1 = -1;
    const int* rec = nullptr;
    if (t < groups) {
        rec = dmap + (size_t) t * XW_DMAP_STRIDE;
        const int sl = rec[0];
        const int cnt = rec[1];
        if (sl >= 0 && cnt > 0) {
            nv = cnt > XW_DMAP_COLS ? XW_DMAP_COLS : cnt;
            ex0 = bank0.load_slot(sl, &s_fault);
            c0 = ex0.codec;
            if constexpr (Pair) {
                ex1 = bank1.load_slot(sl, &s_fault);
                c1 = ex1.codec;
            }
        }
        s_nv[t] = nv;
        s_c0[t] = c0;
        if constexpr (Pair) s_c1[t] = c1;
    }
    __syncthreads();
    if (t == 0 && s_fault) {
        if (bank0.fault) *bank0.fault = s_fault;
        if constexpr (Pair) {
            if (bank1.fault && bank1.fault != bank0.fault) *bank1.fault = s_fault;
        }
    }

    const int items = (rows / XwGeom::COLS) * kparts;
    for (int c = t; c < ncodec; c += XW_DEDUP_THREADS) {
        int cnt = 0, tnv = 0;
        for (int s = 0; s < groups; ++s) {
            const int nv_s = s_nv[s];
            if (nv_s <= 0) continue;
            int mult = (s_c0[s] == c);
            if constexpr (Pair) mult += (s_c1[s] == c);
            if (mult) {
                cnt += mult;
                tnv += mult * nv_s;
            }
        }
        lists[c].count = cnt;
        lists[c].cols = cols;
        lists[c].n = XW_DMAP_COLS;
        lists[c].items = cnt * items;
        lists[c].total_nv = tnv;
    }

    if (t < groups && nv > 0) {
        int col0 = 0, p0 = 0, p1 = 0;
        for (int s = 0; s < t; ++s) {
            const int nv_s = s_nv[s];
            if (nv_s <= 0) continue;
            col0 += Pair ? (2 * nv_s) : nv_s;
            p0 += (s_c0[s] == c0);
            if constexpr (Pair) {
                p0 += (s_c1[s] == c0);
                p1 += (s_c1[s] == c1) + (s_c0[s] == c1);
            }
        }
        if constexpr (Pair) p1 += (c0 == c1);
        auto emit = [&](int m, const XwExpert& ex, int codec, int pos) {
            XwPart& p = lists[codec].p[pos];
            p.B = ex.B; p.suh = ex.suh; p.svh = ex.svh;
            p.rows = rows; p.kparts = kparts; p.item0 = pos * items; p.out_off = 0;
            p.x = x;
            const size_t c_off = (size_t) col0 + (size_t) (m ? nv : 0);
            p.A = A + c_off * (size_t) cols;
            p.P = P + c_off * (size_t) kparts * (size_t) rows;
            p.gsrc = nullptr; p.nv = nv; p.sdiv = m;
            p.xaidx = rec + 2;
            p.aidx = rec + 2 + XW_DMAP_COLS;
        };
        emit(0, ex0, c0, p0);
        if constexpr (Pair) emit(1, ex1, c1, p1);
    }
}

// The prompt list (<= 16 parts, 1,552 B) is read once per block into shared memory, coalesced in 32-bit words.
__device__ __forceinline__ void xw_load_list(const XwPmoeList* __restrict__ Lg, XwPmoeList& L) {
    if (threadIdx.x == 0) {
        L.count = Lg->count; L.cols = Lg->cols; L.n = Lg->n; L.items = Lg->items;
    }
    __syncthreads();
    const int words = L.count * int(sizeof(XwPart) / sizeof(uint32_t));
    auto* dst = reinterpret_cast<uint32_t*>(L.p);
    const auto* src = reinterpret_cast<const uint32_t*>(Lg->p);
    for (int i = threadIdx.x; i < words; i += blockDim.x) dst[i] = src[i];
    __syncthreads();
}

// Prefix-sum table of active columns per part (256 B SMEM vs 12.3 KB XwMoeList) so packed verify/dedup warps map
// global column -> (part, t) via O(log parts) binary search while reading the single part's fields via warp broadcast.
__device__ __forceinline__ void xw_load_nv_prefix(const XwMoeList* __restrict__ Lg, int count, uint16_t* s_end) {
    if (threadIdx.x < count) s_end[threadIdx.x] = uint16_t(Lg->p[threadIdx.x].nv);
    __syncthreads();
    if (threadIdx.x == 0) {
        uint16_t acc = 0;
        for (int i = 0; i < count; ++i) {
            acc += s_end[i];
            s_end[i] = acc;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ bool xw_moe_warp_task(const uint16_t* s_end, int count, int blocks, int g, XwWarpTask& w) {
    const int lane = threadIdx.x & 31;
    const int col = g / blocks;
    const int blk = g % blocks;
    int lo = 0, hi = count - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (col < int(s_end[mid])) hi = mid;
        else lo = mid + 1;
    }
    if (lo >= count || col >= int(s_end[lo])) return false;
    w.part = lo;
    w.t = col - (lo > 0 ? int(s_end[lo - 1]) : 0);
    w.c0 = blk * 128 + lane * 4;
    return true;
}

// n == 1 decode fast path: every part has nv == 1 and direct x / out_off addressing (0 B SMEM, 0 barriers, O(1) map).
static __global__ void xw_moe_had_in_n1(const XwMoeList* __restrict__ Lg, int cols) {
    const int blocks = cols / 128;
    const int g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int part = g / blocks;
    if (part >= Lg->count) return;
    const int c0 = (g % blocks) * 128 + (threadIdx.x & 31) * 4;
    const XwPart& P = Lg->p[part];
    xw_had_row(P.x, P.suh, P.A, c0);
}

static __global__ void xw_moe_out_n1(const XwMoeList* __restrict__ Lg, int rows,
                                     __nv_bfloat16* __restrict__ ya, __nv_bfloat16* __restrict__ yb) {
    const int blocks = rows / 128;
    const int g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int part = g / blocks;
    if (part >= Lg->count) return;
    const int c0 = (g % blocks) * 128 + (threadIdx.x & 31) * 4;
    const XwPart& P = Lg->p[part];
    __nv_bfloat16* base = P.sdiv ? yb : ya;
    xw_out_row(P, 1, 0, c0, base + P.out_off + c0);
}

static __global__ void xw_moe_had_in(const XwMoeList* __restrict__ Lg) {
    const int count = Lg->count;
    if (count <= 0) return;              // uniform across block
    const int cols = Lg->cols;
    const int blocks = cols / 128;
    const int tot_warps = Lg->total_nv * blocks;
    const int block_w0 = (blockIdx.x * blockDim.x) >> 5;
    if (block_w0 >= tot_warps) return;   // uniform across block: idle blocks skip prefix build
    __shared__ uint16_t s_end[XW_MOE_MAX_PARTS];
    xw_load_nv_prefix(Lg, count, s_end);
    const int stride = (gridDim.x * blockDim.x) >> 5;
    const int w0 = block_w0 + (threadIdx.x >> 5);
    for (int g = w0; g < tot_warps; g += stride) {
        XwWarpTask w;
        if (!xw_moe_warp_task(s_end, count, blocks, g, w)) break;
        const XwPart& P = Lg->p[w.part];
        half* a = P.A + (size_t) w.t * cols;
        const int row = P.xaidx ? P.xaidx[w.t] : w.t;
        if (row < 0) {
            *reinterpret_cast<uint2*>(a + w.c0) = make_uint2(0u, 0u);
            continue;
        }
        xw_had_row(P.x + (size_t) row * cols, P.suh, a, w.c0);
    }
}

// A verify / dedup list writes each active column straight at its assignment's row of (P.sdiv ? yb : ya) via P.aidx.
static __global__ void xw_moe_out(const XwMoeList* __restrict__ Lg, __nv_bfloat16* __restrict__ ya,
                                  __nv_bfloat16* __restrict__ yb) {
    const int count = Lg->count;
    if (count <= 0) return;              // uniform across block
    const int blocks = Lg->p[0].rows / 128;
    const int tot_warps = Lg->total_nv * blocks;
    const int block_w0 = (blockIdx.x * blockDim.x) >> 5;
    if (block_w0 >= tot_warps) return;   // uniform across block
    __shared__ uint16_t s_end[XW_MOE_MAX_PARTS];
    xw_load_nv_prefix(Lg, count, s_end);
    const int stride = (gridDim.x * blockDim.x) >> 5;
    const int w0 = block_w0 + (threadIdx.x >> 5);
    for (int g = w0; g < tot_warps; g += stride) {
        XwWarpTask w;
        if (!xw_moe_warp_task(s_end, count, blocks, g, w)) break;
        const XwPart& P = Lg->p[w.part];
        __nv_bfloat16* base = P.sdiv ? yb : ya;
        const int a = P.aidx[w.t];
        if (a < 0) continue;
        xw_out_row(P, P.nv, w.t, w.c0, base + (size_t) a * P.rows + w.c0);
    }
}

// The gemv reads 4 per-part fields (32 B, power-of-2 stride) and keeps uniform rows / kparts / items-per-part (`ipp`)
// once in the 32 B header at the front of dynamic shared memory (sized for a bucketed part count so XwOccCache stays warm).
struct XwGemvPart {
    const uint32_t* B;
    half* A;
    float* P;
    int nv;
    int pad;
};
struct XwGemvList {
    int count, cols, rows, kparts, ipp, items, pad0, pad1;
    XwGemvPart p[XW_MOE_MAX_PARTS];
};
static_assert(offsetof(XwGemvList, p) == 32 && sizeof(XwGemvPart) == 32, "XwGemvList SMEM header layout");
// shared memory of the copy of `parts` parts, in uint32 words (always a multiple of 4 words = 16 B aligned)
__host__ __device__ constexpr int xw_gemv_list_words(int parts) {
    return (32 + parts * int(sizeof(XwGemvPart))) / 4;
}

template <class Codec, int NB>
__global__ __launch_bounds__(XwGeom::THREADS) void xw_moe_gemv(const XwMoeList* __restrict__ Lg, int parts_bucket) {
    if (blockIdx.x >= Lg->items) return;  // uniform across block: idle codecs/blocks skip SMEM load
    const int cnt = Lg->count <= parts_bucket ? Lg->count : parts_bucket;
    if (cnt <= 0) return;
    extern __shared__ __align__(16) uint32_t xw_smem[];
    XwGemvList& L = *reinterpret_cast<XwGemvList*>(xw_smem);
    if (threadIdx.x == 0) {
        const int rows = Lg->p[0].rows;
        const int kparts = Lg->p[0].kparts;
        const int ipp = (rows / XwGeom::COLS) * kparts;
        const int lim = cnt * ipp;
        L.count = cnt; L.cols = Lg->cols; L.rows = rows; L.kparts = kparts;
        L.ipp = ipp; L.items = Lg->items <= lim ? Lg->items : lim;
        L.pad0 = 0; L.pad1 = 0;
    }
    for (int i = threadIdx.x; i < cnt; i += blockDim.x) {
        const XwPart& q = Lg->p[i];
        L.p[i] = {q.B, q.A, q.P, q.nv, 0};
    }
    __syncthreads();
    uint32_t* stage = xw_smem + xw_gemv_list_words(L.count);
    for (int item = blockIdx.x; item < L.items; item += gridDim.x) xw_item<Codec, NB>(L, item, stage);
}

template <class Codec, int NB>
struct XwMoeLaunchState {
    inline static size_t attr_for[kXwMaxDevices] = {};
    inline static XwOccCache occ[kXwMaxDevices] = {};

    // Caller holds Scratch::mtx, serializing attr_for and occ updates across host threads.
    // Default SMEM carveout already achieves full register-limited occupancy (2 CTAs/SM) across 32..48 KB on
    // sm_86/89/120 while preserving L1 cache for n=1 decode; only opt into > 48 KB dynamic SMEM when needed (NB=2).
    static void ensure_attrs(size_t smem, cudaStream_t s, bool warm_only) {
        const int dev = xw_current_device();
        const size_t most = xw_gemv_smem(8 * NB, XW_MOE_MAX_ITEM_SLICES, NB) +
                            size_t(xw_gemv_list_words(XW_MOE_MAX_PARTS)) * 4;
        const size_t optin = tqllm_dev::smem_optin();
        const size_t cap_dyn = most < optin ? most : optin;
        const size_t want_dyn = warm_only ? cap_dyn : (smem > cap_dyn ? smem : cap_dyn);
        const bool need_dyn = warm_only ? (want_dyn > 49152 && want_dyn > attr_for[dev])
                                        : (smem > 49152 && smem > attr_for[dev]);
        if (!need_dyn) return;
        if (!warm_only) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
                throw std::runtime_error(
                    "x3 moe: dynamic SMEM attribute (> 48 KB) not warmed before CUDA graph capture");
            }
        }
        tqllm_dev::set_dyn_smem(xw_moe_gemv<Codec, NB>, int(want_dyn), "xw_moe_gemv<Codec, NB>");
        attr_for[dev] = want_dyn;
    }
};

inline int xw_moe_parts_bucket(int parts) {
    return parts <= 16 ? 16 : (parts <= 32 ? 32 : (parts <= 64 ? 64 : XW_MOE_MAX_PARTS));
}

template <class Codec>
void xw_moe_warm() {
    XwMoeLaunchState<Codec, 1>::ensure_attrs(0, nullptr, /*warm_only=*/true);
    XwMoeLaunchState<Codec, 2>::ensure_attrs(0, nullptr, /*warm_only=*/true);
}

template <class Codec>
void xw_moe_preflight(int parts, int n, int cols, int kparts, cudaStream_t s) {
    if (parts <= 0) return;
    if (parts > XW_MOE_MAX_PARTS || n <= 0 || n > XW_MAX_N)
        throw std::invalid_argument("x3 moe: parts or batch width exceeds window limits");
    const int parts_bucket = xw_moe_parts_bucket(parts);
    const size_t smem = xw_gemv_smem(n, cols / 16 / kparts, n > 8 ? 2 : 1) +
                        size_t(xw_gemv_list_words(parts_bucket)) * 4;
    if (n > 8) XwMoeLaunchState<Codec, 2>::ensure_attrs(smem, s, /*warm_only=*/false);
    else XwMoeLaunchState<Codec, 1>::ensure_attrs(smem, s, /*warm_only=*/false);
}

template <class Codec, int NB>
void xw_moe_gemv_launch(const XwMoeList* L, int items, int parts_bucket, size_t smem, cudaStream_t s) {
    const int dev = xw_current_device();
    XwMoeLaunchState<Codec, NB>::ensure_attrs(smem, s, /*warm_only=*/false);
    const int resident =
        XwMoeLaunchState<Codec, NB>::occ[dev].resident(xw_moe_gemv<Codec, NB>, smem, xw_device_sms(dev));
    xw_moe_gemv<Codec, NB><<<min(items, resident), XwGeom::THREADS, smem, s>>>(L, parts_bucket);
}

// One codec's list (device memory) of at most `parts` parts and `max_cols` total active columns (each part <= n):
// the three launches sized for the bound; part u's column t lands at (sdiv ? yb : ya)[aidx[t] * rows] (or out_off).
template <class Codec>
void xw_moe_matvec(const XwMoeList* L, int parts, int max_cols, int n, int rows, int cols, int kparts,
                   __nv_bfloat16* ya, __nv_bfloat16* yb, cudaStream_t s) {
    if (parts <= 0 || max_cols <= 0) return;
    if (parts > XW_MOE_MAX_PARTS || n <= 0 || n > XW_MAX_N)
        throw std::invalid_argument("x3 moe: parts or batch width exceeds window limits");
    const int items = parts * (rows / XwGeom::COLS) * kparts;
    const int parts_bucket = xw_moe_parts_bucket(parts);
    const size_t smem = xw_gemv_smem(n, cols / 16 / kparts, n > 8 ? 2 : 1) +
                        size_t(xw_gemv_list_words(parts_bucket)) * 4;
    if (n > 8) XwMoeLaunchState<Codec, 2>::ensure_attrs(smem, s, /*warm_only=*/false);
    else XwMoeLaunchState<Codec, 1>::ensure_attrs(smem, s, /*warm_only=*/false);
    if (n == 1) {
        const int in_blocks = ceil_div(parts * (cols / 128), 8);
        const int out_blocks = ceil_div(parts * (rows / 128), 8);
        xw_moe_had_in_n1<<<in_blocks, 256, 0, s>>>(L, cols);
        xw_moe_gemv_launch<Codec, 1>(L, items, parts_bucket, smem, s);
        xw_moe_out_n1<<<out_blocks, 256, 0, s>>>(L, rows, ya, yb);
        return;
    }
    const int max_grid = max(1, 8 * xw_device_sms(xw_current_device()));
    const int in_blocks = min(ceil_div(max_cols * (cols / 128), 8), max_grid);
    const int out_blocks = min(ceil_div(max_cols * (rows / 128), 8), max_grid);
    xw_moe_had_in<<<in_blocks, 256, 0, s>>>(L);
    if (n > 8) xw_moe_gemv_launch<Codec, 2>(L, items, parts_bucket, smem, s);
    else xw_moe_gemv_launch<Codec, 1>(L, items, parts_bucket, smem, s);
    xw_moe_out<<<out_blocks, 256, 0, s>>>(L, ya, yb);
}

// Prompt chunks: one part per (expert, pass of up to XW_MAX_N of its assignments), every part at n = XW_MAX_N (a short
// pass stages zero columns); had_in reads x through the pass's assignment ids and out writes each valid column to its
// assignment's row of y, so the gemv runs one launch for many experts with no gather / scatter copies. The k split is
// the routed-expert one (shape only), so each column equals expert_matvec bit for bit.
static __global__ void xw_pmoe_had_in(const XwPmoeList* __restrict__ Lg, const half* __restrict__ x) {
    __shared__ XwPmoeList L;
    xw_load_list(Lg, L);
    XwWarpTask w;
    if (!xw_warp_task(L, L.cols, w)) return;
    const XwPart& P = L.p[w.part];
    half* ar = P.A + (size_t) w.t * L.cols;
    if (w.t >= P.nv) {
        // Wide kernels (pmoe_wide.cuh) predicate r < nv and zero-fill s_a via cp.async; only narrow16 stages P.A[nv..15].
        if (L.n <= XW_MAX_N) *reinterpret_cast<uint2*>(ar + w.c0) = make_uint2(0u, 0u);
        return;
    }
    xw_had_row(x + (size_t) (P.gsrc[w.t] / P.sdiv) * L.cols, P.suh, ar, w.c0);
}

static __global__ void xw_pmoe_out(const XwPmoeList* __restrict__ Lg, __nv_bfloat16* __restrict__ y) {
    __shared__ XwPmoeList L;
    xw_load_list(Lg, L);
    XwWarpTask w;
    if (!xw_warp_task(L, -1, w)) return;
    const XwPart& P = L.p[w.part];
    if (w.t >= P.nv) return;
    xw_out_row(P, L.n, w.t, w.c0, y + (size_t) P.gsrc[w.t] * P.rows + w.c0);
}

// The gemv over a prompt list. An item = (part, 512-column group, k part): the 8 warps split the columns (64 each, the
// decode path's 4 tiles x 2 batch halves per warp) and every warp runs the item's whole k range, so one staged A slice
// feeds 512 columns (the decode geometry splits k across the warps and feeds 64; there the 49 KB A stage outweighed the
// 24 KB of K4 weights it served). No cross-warp reduction: each warp writes its columns' partial sums.
template <class Codec>
__device__ __forceinline__ void xw_pmoe_prefetch(const XwPart& P, int tile0, int k_slices, int ks0, int ntiles,
                                                 uint32_t (&pf)[XwGeom::PF][Codec::loads_ceil(XwGeom::WNT)]) {
    using G = XwGeom;
    constexpr int TWORDS = Codec::u32words;
    constexpr int LOADS = Codec::loads_ceil(G::WNT);
    constexpr int LSTRIDE = Codec::ld_stride_ceil(G::WNT);
    const int lane = threadIdx.x & 31;
    const size_t slice_stride = (size_t) ntiles * TWORDS;
    const uint32_t* bp = P.B + (size_t) x3_tile_offset(ks0, tile0, ntiles) * TWORDS + lane;
    #pragma unroll
    for (int d = 0; d < G::PF; ++d)
        if (d < k_slices) {
            #pragma unroll
            for (int l = 0; l < LOADS; ++l) {
                const int nlanes = Codec::ld_lanes_load(G::WNT, l);
                pf[d][l] = (nlanes < 32)
                               ? (lane < nlanes ? __ldcs(bp + (size_t) d * slice_stride + l * LSTRIDE) : 0u)
                               : __ldcs(bp + (size_t) d * slice_stride + l * LSTRIDE);
            }
        }
}

template <class Codec>
__device__ __forceinline__ void xw_pmoe_kloop(const XwPart& P, int n, int tile0, int k_slices, int ks0, int ntiles,
                                              const uint32_t* xw_smem, int a_stride, float* out,
                                              uint32_t (&pf)[XwGeom::PF][Codec::loads_ceil(XwGeom::WNT)]) {
    using G = XwGeom;
    constexpr int NB = 2;
    constexpr bool PACKED = Codec::packed_ceil_wnt(G::WNT);
    constexpr int TWORDS = Codec::u32words;
    constexpr int LOADS = Codec::loads_ceil(G::WNT);
    constexpr int LSTRIDE = Codec::ld_stride_ceil(G::WNT);
    const int lane = threadIdx.x & 31;
    const size_t slice_stride = (size_t) ntiles * TWORDS;
    const uint32_t* bp = P.B + (size_t) x3_tile_offset(ks0, tile0, ntiles) * TWORDS + lane;
    auto ld_b = [&](int i, int l) -> uint32_t {
        const int nlanes = Codec::ld_lanes_load(G::WNT, l);
        if (nlanes < 32)
            return lane < nlanes ? __ldcs(bp + (size_t) i * slice_stride + l * LSTRIDE) : 0u;
        return __ldcs(bp + (size_t) i * slice_stride + l * LSTRIDE);
    };
    const int r0 = lane >> 2;
    bool r_ok[NB];
    const uint32_t* As[NB];
    #pragma unroll
    for (int h = 0; h < NB; ++h) {
        r_ok[h] = r0 + 8 * h < n;
        As[h] = xw_smem + (r0 + 8 * h) * a_stride + (lane & 3);
    }
    const typename Codec::Lane codec(lane);
    const half2 hzero = __half2half2(__ushort_as_half(0));
    FragCh ch[G::WNT][NB];
    float2 acc[G::WNT][NB][2];
    #pragma unroll
    for (int t = 0; t < G::WNT; ++t)
        #pragma unroll
        for (int h = 0; h < NB; ++h) {
            ch[t][h][0] = ch[t][h][1] = hzero;
            acc[t][h][0] = acc[t][h][1] = make_float2(0.f, 0.f);
        }
    for (int ib = 0; ib < k_slices; ib += G::PF) {
        #pragma unroll
        for (int d = 0; d < G::PF; ++d) {
            const int i = ib + d;
            if (i >= k_slices) break;
            uint32_t bw[LOADS];
            #pragma unroll
            for (int l = 0; l < LOADS; ++l) bw[l] = pf[d][l];
            uint32_t alo[NB], ahi[NB];
            #pragma unroll
            for (int h = 0; h < NB; ++h) {
                alo[h] = r_ok[h] ? As[h][i * 8] : 0u;
                ahi[h] = r_ok[h] ? As[h][i * 8 + 4] : 0u;
            }
            if (i + G::PF < k_slices) {
                #pragma unroll
                for (int l = 0; l < LOADS; ++l) pf[d][l] = ld_b(i + G::PF, l);
            }
            #pragma unroll
            for (int t = 0; t < G::WNT; ++t) {
                FragB f0, f1;
                codec.template tile<PACKED>(bw, t, f0, f1);
                #pragma unroll
                for (int h = 0; h < NB; ++h) xw_mma(f0, f1, alo[h], ahi[h], ch[t][h]);
            }
            if ((d + 1) % G::FOLD == 0 || i + 1 == k_slices) {
                #pragma unroll
                for (int t = 0; t < G::WNT; ++t)
                    #pragma unroll
                    for (int h = 0; h < NB; ++h)
                        #pragma unroll
                        for (int f = 0; f < 2; ++f) {
                            acc[t][h][f].x += __low2float(ch[t][h][f]);
                            acc[t][h][f].y += __high2float(ch[t][h][f]);
                            ch[t][h][f] = hzero;
                        }
            }
        }
    }
    const int g = lane >> 2, q2 = 2 * (lane & 3);
    #pragma unroll
    for (int t = 0; t < G::WNT; ++t)
        #pragma unroll
        for (int h = 0; h < NB; ++h)
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                const int col = t * 16 + f * 8 + g, r = 8 * h + q2;
                if (r < n) out[(size_t) r * P.rows + col] = acc[t][h][f].x;
                if (r + 1 < n) out[(size_t) (r + 1) * P.rows + col] = acc[t][h][f].y;
            }
}

template <class Codec>
__device__ __forceinline__ void xw_pmoe_kloop_run(const XwPart& P, int n, int tile0, int k_slices, int ks0,
                                                  int ntiles, const uint32_t* xw_smem, int a_stride, float* out) {
    uint32_t pf[XwGeom::PF][Codec::loads_ceil(XwGeom::WNT)];
    xw_pmoe_prefetch<Codec>(P, tile0, k_slices, ks0, ntiles, pf);
    xw_pmoe_kloop<Codec>(P, n, tile0, k_slices, ks0, ntiles, xw_smem, a_stride, out, pf);
}

template <class Codec>
__device__ __forceinline__ void xw_pmoe_item(const XwPart& P, int cols, int n, int item) {
    using G = XwGeom;
    constexpr bool MIXED = Codec::is_mixed;
    const int warp = threadIdx.x / 32;
    const int ntiles = P.rows / 16;
    const int groups = ceil_div(P.rows, XW_PMOE_COLS);
    const int group = item % groups, kp = item / groups;
    const int k_slices = cols / 16 / P.kparts;
    const int ks0 = kp * k_slices;
    const int tile0 = (group * 8 + warp) * G::WNT;
    // P.rows % 128 == 0 => ntiles % 8 == 0 while G::WNT == 4, so every warp is either all-in or all-out.
    const bool active = tile0 < ntiles;
    extern __shared__ __align__(16) uint32_t xw_smem[];
    const int a_words = k_slices * 8, a_stride = xw_a_stride(k_slices);
    auto stage_a = [&]() {
        const uint4* src = reinterpret_cast<const uint4*>(P.A) + (size_t) kp * a_words / 4;
        for (int idx = threadIdx.x; idx < n * a_words / 4; idx += G::THREADS) {
            const int r = idx / (a_words / 4), c = idx % (a_words / 4);
            reinterpret_cast<uint4*>(xw_smem + r * a_stride)[c] = src[(size_t) r * (cols / 8) + c];
        }
        __syncthreads();
    };
    if constexpr (!MIXED) {
        // Overlap initial B-slice loads with A staging + barrier on specialized narrow codecs.
        uint32_t pf[G::PF][Codec::loads_ceil(G::WNT)];
        if (active) xw_pmoe_prefetch<Codec>(P, tile0, k_slices, ks0, ntiles, pf);
        stage_a();
        if (active) {
            float* out = P.P + (size_t) kp * n * P.rows + tile0 * 16;
            xw_pmoe_kloop<Codec>(P, n, tile0, k_slices, ks0, ntiles, xw_smem, a_stride, out, pf);
        }
    } else {
        stage_a();
        if (active) {
            float* out = P.P + (size_t) kp * n * P.rows + tile0 * 16;
            switch (P.out_off) {
                case 16: xw_pmoe_kloop_run<Mul1Codec<2>>(P, n, tile0, k_slices, ks0, ntiles, xw_smem, a_stride, out); break;
                case 24: xw_pmoe_kloop_run<Mul1Codec<3>>(P, n, tile0, k_slices, ks0, ntiles, xw_smem, a_stride, out); break;
                case 32: xw_pmoe_kloop_run<Mul1Codec<4>>(P, n, tile0, k_slices, ks0, ntiles, xw_smem, a_stride, out); break;
                case 40: xw_pmoe_kloop_run<Mul1Codec<5>>(P, n, tile0, k_slices, ks0, ntiles, xw_smem, a_stride, out); break;
                case 48: xw_pmoe_kloop_run<Mul1Codec<6>>(P, n, tile0, k_slices, ks0, ntiles, xw_smem, a_stride, out); break;
                case 56: xw_pmoe_kloop_run<Mul1Codec<7>>(P, n, tile0, k_slices, ks0, ntiles, xw_smem, a_stride, out); break;
                case 64: xw_pmoe_kloop_run<Mul1Codec<8>>(P, n, tile0, k_slices, ks0, ntiles, xw_smem, a_stride, out); break;
                default: break;
            }
        }
    }
    __syncthreads();   // the next item restages A
}
template <class Codec>
__global__ __launch_bounds__(XwGeom::THREADS, 1) void xw_pmoe_gemv(const XwPmoeList* __restrict__ Lg) {
    __shared__ XwPart P;
    __shared__ int base;
    const int items = Lg->items;
    for (int item = blockIdx.x; item < items; item += gridDim.x) {
        if (threadIdx.x == 0) {
            int lo = 0, hi = Lg->count - 1;
            while (lo < hi) { const int mid = (lo + hi + 1) / 2; if (Lg->p[mid].item0 <= item) lo = mid; else hi = mid - 1; }
            P = Lg->p[lo];
            base = P.item0;
        }
        __syncthreads();
        xw_pmoe_item<Codec>(P, Lg->cols, Lg->n, item - base);   // ends with a barrier: P is free for the next item
    }
}
template <class Codec>
void xw_pmoe_gemv_launch(const XwPmoeList* L, int items, size_t smem, cudaStream_t s) {
    // the resident grid for this launch's shared memory (49 KB at MiniMax's 96-slice items: two blocks per SM)
    const int dev = xw_current_device();
    static bool attr_set[kXwMaxDevices] = {};
    if (!attr_set[dev]) {
        const size_t most = size_t(XW_MAX_N) * xw_a_stride(XW_MAX_ITEM_SLICES) * 4;
        tqllm_dev::set_dyn_smem(xw_pmoe_gemv<Codec>, int(most), "xw_pmoe_gemv<Codec>");
        attr_set[dev] = true;
    }
    static XwOccCache occ[kXwMaxDevices];
    const int resident = occ[dev].resident(xw_pmoe_gemv<Codec>, smem, xw_device_sms(dev));
    xw_pmoe_gemv<Codec><<<min(items, resident), XwGeom::THREADS, smem, s>>>(L);
}

// One list (device memory) of `parts` prompt parts: x [tokens or assignments][cols], y [assignments][rows].
template <class Codec>
void xw_pmoe_matvec(const XwPmoeList* L, int parts, int rows, int cols, int kparts, const half* x, __nv_bfloat16* y,
                    cudaStream_t s) {
    constexpr int n = XW_MAX_N;
    xw_pmoe_had_in<<<ceil_div(parts * n * cols / 128, 8), 256, 0, s>>>(L, x);
    xw_pmoe_gemv_launch<Codec>(L, parts * ceil_div(rows, XW_PMOE_COLS) * kparts, size_t(n) * xw_a_stride(cols / 16 / kparts) * 4, s);
    xw_pmoe_out<<<ceil_div(parts * n * rows / 128, 8), 256, 0, s>>>(L, y);
}

// Prompt path helpers: an expert's assignments (groups[0 .. count), assignment a = token * topk + slot) gathered into
// contiguous rows for one GEMM, and its output rows scattered back to y [assignment][rows].
static __global__ void xw_moe_gather(const half* __restrict__ x, const int* __restrict__ group, int count, int topk,
                                     bool per_slot_input, int cols, half* __restrict__ out) {
    const int r = blockIdx.y;
    const int a = group[r], src = per_slot_input ? a : a / topk;
    for (int c = (blockIdx.x * blockDim.x + threadIdx.x) * 8; c < cols; c += gridDim.x * blockDim.x * 8)
        *reinterpret_cast<uint4*>(out + (size_t) r * cols + c) = *reinterpret_cast<const uint4*>(x + (size_t) src * cols + c);
}
static __global__ void xw_moe_scatter(const float* __restrict__ in, const int* __restrict__ group, int rows,
                                      __nv_bfloat16* __restrict__ y) {
    const int r = blockIdx.y, a = group[r];
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < rows; c += gridDim.x * blockDim.x)
        y[(size_t) a * rows + c] = __float2bfloat16(in[(size_t) r * rows + c]);
}

}  // namespace x3
}  // namespace tqllm
