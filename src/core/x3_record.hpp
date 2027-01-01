#pragma once
// X3 record: the GGUF container of one X3 row group. Written by the PAW GGUF adapter and minimax_convert --exl3,
// parsed by the X3 weight format. One record precedes one row-group of trellis/suh/svh bytes; the loader
// may concatenate several records (row groups) into a single byte buffer, so a record is
// self-describing and splittable.
//
// The codec id names how the trellis words become weights. The engines selects it through the host
// codec table (src/formats/x3_codecs.cpp), so a new codec is a new table row, never an edit here.
//
// Layout after the header: trellis (rows/16 * cols/16 * words * 2 B), suh (cols * 2 B),
// svh (rows * 2 B). The kernel math is y = svh * H128( W_hat * H128( suh * x ) ), W_hat from the
// codec named by `codec` (mul1 = exllamav3 trellis; fractional K uses mask 0xAAAA).
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace tqllm {

// Codec ids stored in X3Record::codec. Keep 0 unused so a zeroed record is invalid.
enum X3CodecId : uint16_t {
    X3_CODEC_MUL1 = 1,  // exllamav3 mul1-v1 trellis
};

struct X3Record {
    char     magic[4];  // "X3R2"
    uint32_t rows;      // output rows (multiples of 128)
    uint32_t cols;      // input cols (multiples of 128)
    uint32_t words;     // uint16 per 16x16 tile: 16*K (56 = K3.5, 48 = K3, ...)
    uint16_t codec;     // X3CodecId
    uint16_t flags;     // reserved, 0
};

static_assert(sizeof(X3Record) == 20, "X3Record must be 20 bytes");

inline constexpr char X3_MAGIC[4] = {'X', '3', 'R', '2'};

inline X3Record x3_record_make(uint32_t rows, uint32_t cols, uint32_t words,
                               uint16_t codec, uint16_t flags = 0) {
    X3Record r{};
    std::memcpy(r.magic, X3_MAGIC, 4);
    r.rows = rows;
    r.cols = cols;
    r.words = words;
    r.codec = codec;
    r.flags = flags;
    return r;
}

inline bool x3_record_valid(const X3Record & r) {
    return std::memcmp(r.magic, X3_MAGIC, 4) == 0 && r.rows && r.cols && r.words && r.codec;
}

// Padded expert slot, for a bank whose experts differ in trellis width (an EXL3 pack mixes 1.0 to 2.5 bpw): every expert
// gets a slot of the widest one's size, and the slot itself says which width it holds:
//   [X3Record, X3_SLOT_HEADER bytes] [suh] [svh] [trellis] [unused up to the slot size]
// The record moves with the weights through every copy (disk, host tier, bank, eviction, rebuild), so a width is never
// looked up by slot number and cannot go stale. A padded slot is 128 mod 256 bytes and a uniform body (trellis, suh,
// svh) 0 mod 256, so the byte count alone tells the two apart.
inline constexpr size_t X3_SLOT_HEADER = 128;

// Words per 16x16 tile of the mul1 widths: K 1.0 to 6.0 in half steps, and 8.0.
inline constexpr uint32_t X3_MAX_WORDS = 128;
inline constexpr bool x3_mul1_words_ok(size_t words) { return words % 8 == 0 && words >= 16 && (words <= 96 || words == X3_MAX_WORDS); }

inline size_t x3_trellis_bytes(int rows, int cols, uint32_t words) {
    return size_t(rows / 16) * size_t(cols / 16) * size_t(words) * 2u;
}
inline size_t x3_slot_suh_offset() { return X3_SLOT_HEADER; }
inline size_t x3_slot_svh_offset(int cols) { return X3_SLOT_HEADER + size_t(cols) * 2u; }
inline size_t x3_slot_trellis_offset(int rows, int cols) { return X3_SLOT_HEADER + (size_t(rows) + size_t(cols)) * 2u; }
inline size_t x3_padded_slot_bytes(int rows, int cols, uint32_t max_words) {
    return x3_slot_trellis_offset(rows, cols) + x3_trellis_bytes(rows, cols, max_words);
}

// The widest trellis (words per tile) a padded slot of `bytes` holds; 0 when that is not a padded slot's size.
inline uint32_t x3_padded_slot_words(int rows, int cols, size_t bytes) {
    if (rows <= 0 || cols <= 0 || rows % 128 || cols % 128 || bytes % 256 != X3_SLOT_HEADER) return 0;
    const size_t head = x3_slot_trellis_offset(rows, cols), unit = x3_trellis_bytes(rows, cols, 8);
    if (bytes <= head || (bytes - head) % unit) return 0;
    const size_t steps = (bytes - head) / unit;
    return x3_mul1_words_ok(steps * 8) ? uint32_t(steps * 8) : 0;
}

// The width of the expert a padded slot holds now, 0 when its record does not fit the slot (never filled, or torn).
inline uint32_t x3_padded_slot_held(const void * slot, size_t bytes, int rows, int cols) {
    const uint32_t most = x3_padded_slot_words(rows, cols, bytes);
    if (!slot || !most) return 0;
    X3Record r{};
    std::memcpy(&r, slot, sizeof r);
    return x3_record_valid(r) && r.codec == X3_CODEC_MUL1 && r.flags == 0 && int(r.rows) == rows && int(r.cols) == cols &&
                   x3_mul1_words_ok(r.words) && r.words <= most ? r.words : 0;
}

} // namespace tqllm
