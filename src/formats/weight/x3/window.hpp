#pragma once
// window.hpp: the host-visible plan of the X3 window GEMV (kernels in gemv_window.cu). Plain C++ so the
// format layer (src/formats/x3.cpp) can build a list without seeing a kernel: one XwList = the row parts of
// one matvec that share a codec; the codec table's `window` entry runs it.
#include "x3_record.hpp"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

namespace tqllm {
namespace x3 {

constexpr int XW_MAX_PARTS = 8;
constexpr int XW_MAX_N = 16;
constexpr int XW_MAX_ITEM_SLICES = 160;   // k slices per gemv item: the A stage stays <= 41 KB at n = 8 (two blocks per SM)
// Routed-expert items were tried at 192 slices (x3-moe-bench --cold: +8-10 % at n = 1-4, -20 % at n = 8, where the
// 49.3 KB stage plus the list copy no longer fits two blocks per SM). Kept at the dense bound: another kparts is
// another fp32 summation order for every column, and vbench at 192 slices moved the greedy text of all nine prompts
// (prose 2 stopped repeating: acceptance 79/515 -> 415/534), so its row is not comparable with the base row.
constexpr int XW_MOE_MAX_ITEM_SLICES = XW_MAX_ITEM_SLICES;

// gemv block geometry: WK warps split an item's k slices, each warp owns WNT adjacent 16-column tiles,
// default PF k slices of weights in flight per warp (wide codecs override via xw_gemv_pf), fp16 accumulators
// folded to fp32 every FOLD slices.
struct XwGeom {
    static constexpr int WK = 8, WNT = 4, PF = 4, FOLD = 2;
    static constexpr int THREADS = WK * 32;
    static constexpr int COLS = WNT * 16;
};

// One row part of the matrix as the window kernels see it.
struct XwPart {
    const uint32_t* B;   // trellis words, tiles k-major (x3_tile_offset)
    const half* suh;     // [cols]
    const half* svh;     // [rows]
    half* A;             // scratch [nv][cols]: H128(x * suh)
    float* P;            // scratch [kparts][nv][rows]: per-k-part partial sums
    int rows;            // output rows of the part
    int kparts;          // k split across items (divides cols / 16)
    int item0;           // first gemv item of this part
    int out_off;         // row offset of the part inside y (dense / decode lists); 0 when aidx is set. Prompt lists of
                         // a padded bank: the trellis words the host launches this part with (x3_slot_check)
    const half* x;       // per-part input [cols] (MoE lists and grouped_slices; nullptr = call's x)
    const int* gsrc;     // prompt MoE lists: the pass's assignment ids (column t = assignment gsrc[t])
    int nv;              // active packed columns (routed MoE: 1..L.n; prompt MoE: valid columns of the pass)
    int sdiv;            // routed MoE: output buffer selector (0 = ya, 1 = yb); prompt MoE: input row = a / sdiv
    // Routed MoE verify / dedup lists: packed aidx[0..nv-1] gives the output assignment row in (sdiv ? yb : ya), and
    // xaidx[0..nv-1] gives the input row in x (token row or assignment row).
    const int* aidx;
    const int* xaidx;
};

struct XwList {
    XwPart p[XW_MAX_PARTS];
    float* y_f32[XW_MAX_PARTS];  // optional per-part FP32 output base (nullptr = use y + ldy)
    int count;
    int cols;            // input size (shared by all parts)
    int ldx;             // input row stride in halfs (0 or cols for dense; groups * cols for grouped_slices)
    int n;               // batch columns 1..XW_MAX_N
    int items;           // total gemv items
};

// MoE: one part per (token, routed slot) or per deduplicated expert group, built on the device from routing ids or a
// dedup map (dmap) so decode and verify never wait for the host. The k split depends on the shape only.
constexpr int XW_MOE_MAX_PARTS = XW_MAX_N * 8;   // 128 parts: 2 * n * topk paired up to n=8, topk=8 wide verify
constexpr int XW_PMOE_MAX_PARTS = 16;            // prompt expert lists: at most 16 (expert, pass) parts per list
constexpr int XW_DMAP_COLS = 8;                  // matches tqllm_cuda::kDedupCols
constexpr int XW_DMAP_STRIDE = 2 + 2 * XW_DMAP_COLS;  // matches tqllm_cuda::kDedupStride (18)
constexpr int XW_PMOE_COLS = 8 * XwGeom::COLS;   // prompt expert lists: output columns per item (8 warps x 64)
constexpr int XW_PMOE_WIDE_N = 64;               // wide K-tiled prompt expert pass (8 MMA batch halves)
constexpr int XW_PMOE_WIDE128_N = 128;           // extra-wide K-tiled prompt expert pass (16 MMA batch halves)
constexpr int XW_PMOE_WIDE_COLS = 128;           // wide prompt expert output columns per item (8 warps x 16)
struct XwMoeList {
    XwPart p[XW_MOE_MAX_PARTS];
    int count;
    int cols;
    int n;               // upper bound on active columns per part (1..XW_MAX_N)
    int items;
    int total_nv;        // sum of p[0..count-1].nv (active packed columns in routed MoE lists)
};
struct XwPmoeList {
    XwPart p[XW_PMOE_MAX_PARTS];
    int count;
    int cols;
    int n;               // pass width (XW_MAX_N, XW_PMOE_WIDE_N, or XW_PMOE_WIDE128_N)
    int items;
};

// One routed expert of a bank: its row group, and the slot of its codec in the bank's codec list.
struct XwExpert {
    const uint32_t* B;
    const half* suh;
    const half* svh;
    int codec;
};

// Routed-expert bank descriptor: a device XwExpert table (`table != nullptr`, mixed codecs), or a strided device bank
// (MixedExpertCache) of uniform slots (one codec) or of padded slots (x3_record.hpp), whose codec is read from the record
// in the slot itself when the kernel runs. A slot without a valid record sets *fault (host memory the next host call or
// synchronisation checks) and decodes as the narrowest codec, which stays inside the slot.
struct XwBank {
    const XwExpert* table = nullptr;
    const char* base = nullptr;
    size_t stride = 0;
    const uint64_t* at = nullptr;          // padded, slots of their own size: device table of slot offsets, ascending
    int slots = 0;                         // with `at`: its length
    size_t trellis = 0, suh = 0, svh = 0;  // offsets in a slot
    bool padded = false;
    uint8_t codec_of[16] = {};             // padded: trellis words / 8 -> codec slot, XW_NO_CODEC for a width not in use
    int* fault = nullptr;
    static constexpr uint8_t XW_NO_CODEC = 0xff;
    __host__ __device__ __forceinline__ int padded_codec(const X3Record& r) const {
        const uint32_t kh = r.words / 8;
        const bool ok = r.magic[0] == 'X' && r.magic[1] == '3' && r.magic[2] == 'R' && r.magic[3] == '2' &&
                        r.codec == X3_CODEC_MUL1 && r.words % 8 == 0 && kh < 16;
        return ok ? codec_of[kh] : XW_NO_CODEC;
    }
    // the slot at `p`, an address operator[] gave out
    __host__ __device__ __forceinline__ int slot_of(const char* p) const {
        const size_t off = size_t(p - base);
        if (!at) return int(off / stride);
        int s = 0;
        while (s + 1 < slots && size_t(at[s + 1]) <= off) ++s;
        return s;
    }
    __host__ __device__ __forceinline__ XwExpert load_slot(int slot, int* shared_fault) const {
        if (table) return table[slot];
        const char* p;
        int codec = 0;
        if (!padded) {
            p = base + size_t(slot) * stride;
        } else {
            p = base + (at ? size_t(at[slot]) : size_t(slot) * stride);
            codec = padded_codec(*reinterpret_cast<const X3Record*>(p));
            if (codec == XW_NO_CODEC) {
#ifdef __CUDA_ARCH__
                if (shared_fault) atomicMax(shared_fault, slot + 1);
                else if (fault) *fault = slot + 1;
#else
                if (shared_fault) *shared_fault = slot + 1;
                else if (fault) *fault = slot + 1;
#endif
                codec = 0;
            }
        }
        return {reinterpret_cast<const uint32_t*>(p + trellis),
                reinterpret_cast<const half*>(p + suh),
                reinterpret_cast<const half*>(p + svh),
                codec};
    }
    __host__ __device__ __forceinline__ XwExpert operator[](int slot) const {
        return load_slot(slot, nullptr);
    }
};

inline int xw_moe_kparts(int cols) {
    int kp = 1;
    while (cols / 16 / kp > XW_MOE_MAX_ITEM_SLICES && (cols / 16) % (2 * kp) == 0) kp *= 2;
    return kp;
}

// Prompt expert lists keep the short item: xw_pmoe_item stages an item's whole k range for all XW_MAX_N rows at once
// (no WK split), so its A stage bounds the launch on its own.
inline int xw_pmoe_kparts(int cols) {
    int kp = 1;
    while (cols / 16 / kp > XW_MAX_ITEM_SLICES && (cols / 16) % (2 * kp) == 0) kp *= 2;
    return kp;
}

// Promote a codec's tiny narrow16 remainder tails (1..32 tokens) into wide64 (128-col items) when they fit in
// <= 1 SM wave standalone, or merge into an already-open wide64 list without exceeding 2 SM waves or `w64_lim`.
// Avoids underfilled narrow16 launches (512-col items -> 10-20 CTAs) while keeping many-small-expert prompts on narrow16.
constexpr bool xw_pmoe_promote_narrow_tails(int tail_cnt, int w64_rem, int w64_lim, int w64_items,
                                            int dev_sms) noexcept {
    if (tail_cnt <= 0 || w64_lim <= 0 || w64_items <= 0 || dev_sms <= 0) return false;
    if (tail_cnt <= w64_lim && int64_t(tail_cnt) * w64_items <= dev_sms) return true;
    return w64_rem > 0 && w64_rem < w64_lim && tail_cnt <= w64_lim - w64_rem &&
           int64_t(w64_rem + tail_cnt) * w64_items <= int64_t(2) * dev_sms;
}

// Max wide prompt-MoE parts per launch: big-SM cards (e.g. RTX PRO 6000: 188 SM / 128 MiB L2)
// allow 16 BN=64 parts (1024 tokens) per list; smaller GPUs (GB10, RTX 30/50) stay at 8.
constexpr int xw_pmoe_max_wide_parts(int dev_sms, int pass_n, int max_parts) noexcept {
    const int cap = (pass_n == XW_PMOE_WIDE_N && dev_sms >= 128) ? 16 : 8;
    return cap < max_parts ? cap : max_parts;
}

// Minimum tokens in a prompt-expert run to enter the BN=64 wide path directly (lower for wide-K down matrices).
constexpr int xw_pmoe_wide_min_tokens(int cols, int narrow_n) noexcept {
    return cols >= 4096 ? 24 : 2 * narrow_n;
}

// k split for one part: doubled while the launch is short of items or an item exceeds XW_MAX_ITEM_SLICES,
// keeping >= 8 slices per warp. Depends on (rows, cols) only, never n: column t is then bit-identical for
// every n (the drafter's verify batch equals plain decode).
inline int xw_kparts(int rows, int cols, int num_sms) {
    const int groups = rows / XwGeom::COLS, kslices = cols / 16;
    const int target = 4 * num_sms;
    int kp = 1;
    while ((groups * kp < target || kslices / kp > XW_MAX_ITEM_SLICES) && kslices % (2 * kp) == 0 &&
           kslices / (2 * kp) >= 8 * XwGeom::WK)
        kp *= 2;
    return kp;
}

inline size_t xw_align(size_t b) { return (b + 255) & ~(size_t) 255; }

// Scratch of one list of parts (rows[i], shared cols), sized for XW_MAX_N: A then the partial sums.
inline size_t xw_scratch_bytes(const int* rows, int count, int cols, int num_sms) {
    size_t p = 0;
    for (int i = 0; i < count; ++i) p += (size_t) xw_kparts(rows[i], cols, num_sms) * XW_MAX_N * rows[i] * sizeof(float);
    return xw_align((size_t) count * XW_MAX_N * cols * sizeof(half)) + p;
}

inline void xw_begin(XwList& L, int cols, int n) {
    L = {};
    L.cols = cols; L.ldx = cols; L.n = n;
}

// Appends a part; returns false when the list is full.
inline bool xw_add(XwList& L, const uint16_t* B, const half* suh, const half* svh, int rows, int out_off, int num_sms) {
    if (L.count == XW_MAX_PARTS) return false;
    XwPart& p = L.p[L.count++];
    p.B = reinterpret_cast<const uint32_t*>(B);
    p.suh = suh; p.svh = svh; p.rows = rows; p.out_off = out_off;
    p.kparts = xw_kparts(rows, L.cols, num_sms);
    p.item0 = L.items;
    p.A = nullptr; p.P = nullptr; p.x = nullptr; p.aidx = nullptr; p.xaidx = nullptr;
    L.items += (rows / XwGeom::COLS) * p.kparts;
    return true;
}

// Points the parts' A / P at `scratch` (at least xw_scratch_bytes of the same parts).
inline void xw_bind_scratch(XwList& L, void* scratch) {
    char* base = static_cast<char*>(scratch);
    float* P = reinterpret_cast<float*>(base + xw_align((size_t) L.count * XW_MAX_N * L.cols * sizeof(half)));
    for (int i = 0; i < L.count; ++i) {
        L.p[i].A = reinterpret_cast<half*>(base) + (size_t) i * XW_MAX_N * L.cols;
        L.p[i].P = P;
        P += (size_t) L.p[i].kparts * XW_MAX_N * L.p[i].rows;
    }
}

}  // namespace x3
}  // namespace tqllm
