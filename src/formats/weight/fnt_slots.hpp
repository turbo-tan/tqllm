#pragma once
// Expert slots that carry their own rate (docs/reference/formats.md "Rate groups"): one expert's matrix as the expert banks
// hold it when the experts of a layer are stored at different rates. A slot is a FntSlot header, the trellis streams
// [rows][cols / 128][k * 8 B] and the FP16 scales [rows][cols / group], then zeros up to the bank's slot size. A bank holds
// slots of one group size (GGML_FNT_SLOTS: 512, GGML_FNT_SLOTS768: 768). The kernels (fnt_kernels.cuh, FntAnyRate) read k
// from the slot they decode, so an evicted slot cannot disagree with its rate.
// Host-only, no CUDA.
#include "gguf.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace tqllm {

struct FntSlot {
    static constexpr uint32_t kMagic = 0x534C5446u, kMagic768 = 0x364C5446u;  // "FTLS", "FTL6"
    uint32_t magic = kMagic, k = 0, rows = 0, cols = 0;
};
static_assert(sizeof(FntSlot) == 16, "the streams behind the header stay 16-byte aligned");

// a slot may hold k = 2 .. fnt_slot_max_k(group), the rates the file types have for that group
constexpr int fnt_slot_max_k(int group) { return group == 768 ? 5 : 8; }
constexpr uint32_t fnt_slot_magic(int group) { return group == 768 ? FntSlot::kMagic768 : FntSlot::kMagic; }
// the bank type for experts stored as `type`; 0: no slots for it
inline uint32_t fnt_slots_type(uint32_t type) {
    return gguf_fnt_g512(type) ? uint32_t(GGML_FNT_SLOTS) : gguf_fnt_g768(type) ? uint32_t(GGML_FNT_SLOTS768) : 0u;
}
inline size_t fnt_slot_bytes(int rows, int cols, int k, int group = 512) {
    return sizeof(FntSlot) + size_t(rows) * (size_t(cols / 128) * 8 * size_t(k) + size_t(cols / group) * 2);
}
// Checks a slot of `bytes`; returns its header.
inline FntSlot fnt_slot_header(const char * slot, size_t bytes, int rows, int cols, int group = 512) {
    FntSlot h{};
    if (!slot || bytes < sizeof h) throw std::invalid_argument("FNT slot: too short");
    std::memcpy(&h, slot, sizeof h);
    if (h.magic != fnt_slot_magic(group) || h.k < 2 || int64_t(h.k) > fnt_slot_max_k(group) || h.rows != uint32_t(rows) || h.cols != uint32_t(cols) ||
        cols % group || fnt_slot_bytes(rows, cols, int(h.k), group) > bytes)
        throw std::invalid_argument("FNT slot: the header does not match the bank");
    return h;
}
// Writes one expert's stored bytes (groups of an FP16 scale + one stream per 128 weights) as a slot of `slot_bytes` to `out`.
inline void fnt_slot_write(const char * raw, size_t raw_bytes, uint32_t type, int rows, int cols, char * out, size_t slot_bytes) {
    const int group = gguf_fnt_group(type);
    if (!fnt_slots_type(type) || rows <= 0 || cols <= 0 || cols % group) throw std::invalid_argument("FNT slot: unsupported type or shape");
    const int k = gguf_fnt_kb(type);
    const size_t streams = size_t(k) * size_t(group / 16), groups = size_t(rows) * size_t(cols / group);
    if (raw_bytes != groups * (2 + streams) || slot_bytes < fnt_slot_bytes(rows, cols, k, group)) throw std::invalid_argument("FNT slot: byte count differs");
    const FntSlot h{fnt_slot_magic(group), uint32_t(k), uint32_t(rows), uint32_t(cols)};
    std::memcpy(out, &h, sizeof h);
    char * w = out + sizeof h, * sc = w + groups * streams;
    for (size_t g = 0; g < groups; ++g) {
        std::memcpy(sc + 2 * g, raw + g * (2 + streams), 2);
        std::memcpy(w + g * streams, raw + g * (2 + streams) + 2, streams);
    }
    const size_t used = fnt_slot_bytes(rows, cols, k, group);
    std::memset(out + used, 0, slot_bytes - used);
}
inline std::vector<char> fnt_slot(const char * raw, size_t raw_bytes, uint32_t type, int rows, int cols, size_t slot_bytes) {
    std::vector<char> out(slot_bytes);
    fnt_slot_write(raw, raw_bytes, type, rows, cols, out.data(), slot_bytes);
    return out;
}

}  // namespace tqllm
