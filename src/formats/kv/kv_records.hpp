#pragma once
// KV-cache record layouts and codec ids of the TQ3_0 family (src/formats/kv), shared by the attention kernels and the
// models that allocate the caches.
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>

namespace tqllm_cuda {

// llama.cpp-tq3 TQ3_0 for a 256-dim KV row: 8 blocks of 32 values, each rotated (TQ3_0 signs, 32-point WHT / sqrt(32))
// and quantised to the 8 TQ3_0 levels with the block's fp16 RMS. Block b's 32 codes: w[3b .. 3b + 2], code i
// at bits 3i (96-bit little endian), i.e. 12-bit groups of 4 codes.
struct Tq3KV256 {
    __half rms[8];
    uint32_t w[24];
};
static_assert(sizeof(Tq3KV256) == 112);

// 2-bit V cache record for a 256-dim row: eight fp16 RMS values and 32 two-bit codes per 32-value block.
struct Tq2V256 {
    __half rms[8];
    uint32_t w[16];
};
static_assert(sizeof(Tq2V256) == 80);

// Rotated 8-bit / 4-bit KV rows (same TQ3_0 rotation per 32 values): fp16 scale d per block, value = q * d (q8) or
// (q - 8) * d (q4, value i in nibble i % 2 of byte i / 2, low nibble first).
struct Q8KV256 {
    __half d[8];
    int8_t q[256];
};
static_assert(sizeof(Q8KV256) == 272);
struct Q4KV256 {
    __half d[8];
    uint8_t q[128];
};
static_assert(sizeof(Q4KV256) == 144);
// Trellis-coded 2-bit V row (TCQ; idea from spiritbuun/buun-llama-cpp, own implementation): two 128-value groups of 9 words. Group bits 0..261:
// 6 initial-state bits, then 128 two-bit symbols; value t = codebook[bits 2t .. 2t + 7] * norm in the group's 128-point
// WHT basis. Bits 272..287 (high half of word 8): fp16 norm.
struct Tcq2V256 {
    uint32_t w[18];
};
static_assert(sizeof(Tcq2V256) == 72);
// Trellis-coded 3-bit K row: two 128-value groups of 13 words; group bits 0..389: 6 initial-state bits, then 128 three-bit symbols;
// value t = codebook[bits 3t .. 3t + 8] * norm in the group's 128-point WHT basis; bits 400..415 (high half of word 12): fp16 norm.
struct Tcq3K256 {
    uint32_t w[26];
};
static_assert(sizeof(Tcq3K256) == 104);

// Split cache: K and V codecs chosen independently (same attention kernel, codec policies per side; head_dim 256).
// Tq3: TQ3_0 record (Tq3KV256). Tq2s: scalar 2-bit V record (Tq2V256), V only. Q8 / Q4: rotated Q8KV256 / Q4KV256.
enum class KvCodec : int { Tq3 = 0, Tq2s = 1, Q8 = 2, Q4 = 3, Tcq2 = 4, Tcq3 = 5 };  // Tcq2: Tcq2V256, V only; Tcq3: Tcq3K256, K only
// TqCache stand-in for the compacted prefix of a sequence: the main kernels read cache positions from *start (a multiple
// of 32) and one extra partial covers the stand-in rows. Partial scratch needs one more split than without it.
struct KvStandIn256 {  // one stand-in row of one KV head: int8 values with an fp16 scale per 32 (272 B)
    __half s[8];
    int8_t q[256];
};
struct KvCompactSeg {
    const int * start = nullptr;          // device
    const KvStandIn256 * k = nullptr;     // [rows][kvheads], original basis
    const KvStandIn256 * v = nullptr;     // [rows][kvheads], TQ3 rotated basis
    const float * bias = nullptr;         // [rows][kvheads], log weights
    const int * n = nullptr;              // device: rows in use
    float * split_buf = nullptr;          // optional: row-split partials, split_cap x (256 + 2) floats; null: no row splits
    int split_cap = 0;                    // query-head rows x splits the buffer holds
};
size_t kv_compact_split_floats(int nver, int heads);  // split_buf size for verify blocks of up to nver columns

}  // namespace tqllm_cuda
