#pragma once
// Expert slots that carry their own rate (docs/reference/formats.md "Rate groups"): one expert's matrix as the expert banks
// hold it when the experts of a layer are stored at different rates. A slot is a FntSlot header, the trellis streams
// [rows][cols / 128][k * 8 B] and the FP16 scales [rows][cols / 512], then zeros up to the bank's slot size. The kernels
// (fnt_kernels.cuh, FntAnyRate) read k from the slot they decode, so an evicted slot cannot disagree with its rate.
// Host-only, no CUDA.
#include "gguf.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace tqllm {

struct FntSlot {
    static constexpr uint32_t kMagic = 0x534C5446u;  // "FTLS"
    uint32_t magic = kMagic, k = 0, rows = 0, cols = 0;
};
static_assert(sizeof(FntSlot) == 16, "the streams behind the header stay 16-byte aligned");

// the rates a slot may hold: FNT-k over 512-weight groups
inline bool fnt_slot_type(uint32_t type) { return gguf_fnt_g512(type); }
inline size_t fnt_slot_bytes(int rows, int cols, int k) {
    return sizeof(FntSlot) + size_t(rows) * (size_t(cols / 128) * 8 * size_t(k) + size_t(cols / 512) * 2);
}
// Checks a slot of `bytes`; returns its header.
inline FntSlot fnt_slot_header(const char * slot, size_t bytes, int rows, int cols) {
    FntSlot h{};
    if (!slot || bytes < sizeof h) throw std::invalid_argument("FNT slot: too short");
    std::memcpy(&h, slot, sizeof h);
    if (h.magic != FntSlot::kMagic || h.k < 2 || h.k > 8 || h.rows != uint32_t(rows) || h.cols != uint32_t(cols) ||
        fnt_slot_bytes(rows, cols, int(h.k)) > bytes)
        throw std::invalid_argument("FNT slot: the header does not match the bank");
    return h;
}
// One expert's stored bytes (groups of an FP16 scale + 4 streams) as a slot of `slot_bytes`.
inline std::vector<char> fnt_slot(const char * raw, size_t raw_bytes, uint32_t type, int rows, int cols, size_t slot_bytes) {
    if (!fnt_slot_type(type) || rows <= 0 || cols <= 0 || cols % 512) throw std::invalid_argument("FNT slot: unsupported type or shape");
    const int k = gguf_fnt_kb(type);
    const size_t streams = size_t(k) * 32, groups = size_t(rows) * size_t(cols / 512);
    if (raw_bytes != groups * (2 + streams) || slot_bytes < fnt_slot_bytes(rows, cols, k)) throw std::invalid_argument("FNT slot: byte count differs");
    std::vector<char> out(slot_bytes, 0);
    const FntSlot h{FntSlot::kMagic, uint32_t(k), uint32_t(rows), uint32_t(cols)};
    std::memcpy(out.data(), &h, sizeof h);
    char * w = out.data() + sizeof h, * sc = w + groups * streams;
    for (size_t g = 0; g < groups; ++g) {
        std::memcpy(sc + 2 * g, raw + g * (2 + streams), 2);
        std::memcpy(w + g * streams, raw + g * (2 + streams) + 2, streams);
    }
    return out;
}

}  // namespace tqllm
