#pragma once

#include "fitq_mat.hpp"
#include "safetensors.hpp"

#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace tqllm::fitq {

struct V2Packed {
    uint8_t code = 0;          // FITQ 2.0 packed code (fq0p5..fq6)
    uint8_t rot_in_log2 = 0;   // 7 (128)
    uint8_t rot_out_log2 = 0;  // 0 (1) or 7 (128)
    uint32_t rows = 0;
    uint32_t cols = 0;
    float unit = 0.0f;
    std::string sign_in;        // name in V2Manifest::signs
    std::string part_streams;   // safetensors key for U32 [cols/16, rows/16, W]
    std::string part_s_row;     // safetensors key for F32 [rows]
    std::string part_out_signs; // safetensors key for U32 [rows/32], empty when rot_out == 1
};

struct V2Plain8 {
    uint8_t rot_in_log2 = 0;   // 0 (1) or 7 (128)
    uint8_t rot_out_log2 = 0;  // 0 (1) or 7 (128)
    uint32_t rows = 0;
    uint32_t cols = 0;
    std::string sign_in;        // name in V2Manifest::signs, empty when rot_in == 1
    std::string part_u8;        // safetensors key for U8 [rows, cols]
    std::string part_s_row;     // safetensors key for F32 [rows]
    std::string part_out_signs; // safetensors key for U32 [rows/32], empty when rot_out == 1
};

struct V2Int8Row {
    uint32_t rows = 0;
    uint32_t cols = 0;
    std::string part_scale;     // safetensors key for F16 [rows]
    std::string part_u8;        // safetensors key for U8 [rows, cols]
};

struct V2PackedRow {
    uint8_t code = 0;           // FITQ 2.0 packed code (fq0p5..fq6)
    uint32_t rows = 0;
    uint32_t cols = 0;
    float unit = 0.0f;
    std::string part_scale;     // safetensors key for F16 [rows]
    std::string part_streams;   // safetensors key for U32 [rows, row_words]
};

struct V2Sign {
    uint32_t n = 0;
    uint32_t block = 128;
    std::string part_bits;      // safetensors key for U32 [n/32]
};

struct V2Manifest {
    std::unordered_map<std::string, V2Packed> packed;
    std::unordered_map<std::string, V2Plain8> plain8;
    std::unordered_map<std::string, V2Int8Row> int8row;
    std::unordered_map<std::string, V2PackedRow> packedrow;
    std::unordered_map<std::string, V2Sign> signs;

    const V2Packed * find_packed(const std::string & name) const;
    const V2Plain8 * find_plain8(const std::string & name) const;
    const V2Int8Row * find_int8row(const std::string & name) const;
    const V2PackedRow * find_packedrow(const std::string & name) const;
    const V2Sign * find_sign(const std::string & name) const;
};

struct V2MatParts {
    FitqMat hdr{};
    SafeTensor in_signs;   // bytes == 0 when rot_in == 1 (plain8 only)
    SafeTensor s_row;
    SafeTensor out_signs;  // bytes == 0 when rot_out == 1
    SafeTensor streams;    // streams U32 for packed, or u8 U8 for plain8
    uint64_t payload_bytes = 0;  // header + parts (unpadded)
};

struct V2TableParts {
    uint8_t code = kFitqCodePlain8;  // kFitqCodePlain8 for int8row, fq code for packedrow
    uint32_t rows = 0;
    uint32_t cols = 0;
    float unit = 1.0f;
    SafeTensor scale;                // F16 [rows]
    SafeTensor data;                 // U8 [rows, cols] or U32 [rows, row_words]
};

// True when `dir` contains a regular `fitq_manifest.json` file.
bool is_fitq2_folder(const std::filesystem::path & dir);

// Fast streaming parser for `dir / "fitq_manifest.json"`.
// Validates format=="FITQ", version==2, tile_order=="input_major", and every packed/plain8/int8row/packedrow/signs record.
V2Manifest parse_fitq2_manifest(const std::filesystem::path & dir);

// Maps FITQ 2.0 code id (fq0p5..fq6 or plain8) to its dense GgmlType (GGML_FITQ2_*).
uint32_t fitq2_dense_gguf_type(uint8_t code);

// True when `bits` encodes a finite normal IEEE-754 FP32 row scale (|s| >= 2^-126, FORMAT.md section 1.2 rule 9).
inline bool fitq2_valid_f32_scale_bits(uint32_t bits) noexcept {
    const uint32_t exp = (bits >> 23) & 0xffu;
    return exp != 0u && exp != 0xffu;
}

// Nonthrowing F32 row-scale validation for a validated FITQ 2.0 FitqMat payload.
bool try_validate_fitq2_f32_scales(const char * raw, size_t size, const FitqMat & hdr) noexcept;

// Validate all F32 row scales in a validated FITQ 2.0 FitqMat payload before GPU upload or CPU execution.
void validate_fitq2_f32_scales(std::span<const char> raw, const FitqMat & hdr, const char * prefix);

// 64-byte aligned uniform expert slot byte size for a validated FITQ 2.0 header.
uint32_t fitq2_slot_bytes(const FitqMat & hdr);

// Resolve safetensors entries and build a validated FitqMat header for one packed or plain8 record.
V2MatParts resolve_fitq2_parts(const V2Manifest & manifest,
                               const std::string & name,
                               const V2Packed & rec,
                               const std::map<std::string, SafeTensor> & st_index);
V2MatParts resolve_fitq2_plain8_parts(const V2Manifest & manifest,
                                      const std::string & name,
                                      const V2Plain8 & rec,
                                      const std::map<std::string, SafeTensor> & st_index);
V2TableParts resolve_fitq2_int8row_parts(const std::string & name,
                                         const V2Int8Row & rec,
                                         const std::map<std::string, SafeTensor> & st_index);
V2TableParts resolve_fitq2_packedrow_parts(const std::string & name,
                                           const V2PackedRow & rec,
                                           const std::map<std::string, SafeTensor> & st_index);

// Validate a serialized FITQ 2.0 FitqMat payload header and section sizes.
// expected_rows/cols <= 0 skip shape match; expected_code < 0 skips code match;
// require_expert: -1 allow dense or expert, 0 require dense (slot_bytes == 0), 1 require expert (slot_bytes > 0).
bool try_validate_fitq2_header(const char * data, size_t size,
                               int64_t expected_rows, int64_t expected_cols,
                               int expected_code, int require_expert,
                               FitqMat & hdr_out, const char ** err_out = nullptr) noexcept;
FitqMat validate_fitq2_header(std::span<const char> raw,
                              int64_t expected_rows, int64_t expected_cols,
                              int expected_code, int require_expert,
                              const char * prefix);

// Permute 128-aligned row and/or column blocks of a validated FITQ 2.0 FitqMat payload (packed or plain8).
// `row_order` / `col_order` map output block j -> source block order[j] of size `block` starting at `offset`.
std::vector<char> reorder_fitq2_payload(std::span<const char> raw,
                                        const std::vector<uint32_t> & row_order, uint64_t row_block, uint64_t row_offset,
                                        const std::vector<uint32_t> & col_order, uint64_t col_block, uint64_t col_offset);

// Extract a 128-aligned contiguous row range [row_start, row_start + row_count) from a validated dense FITQ 2.0
// FitqMat payload (packed or plain8, slot_bytes == 0).
std::vector<char> slice_fitq2_dense_rows(std::span<const char> raw, uint32_t row_start, uint32_t row_count);

// Vertically concatenate >= 2 validated dense FITQ 2.0 FitqMat payloads (slot_bytes == 0, packed or plain8) that share
// identical code, cols, rot_in_log2, rot_out_log2, flags, unit, centre, and input sign bits.
// Safe even if any part aliases `out`. Returns false (clearing `out`) if invalid, incompatible, or overflowing 32-bit header fields.
bool try_concat_fitq2_dense_payloads(std::span<const std::span<const char>> parts,
                                     std::vector<char> & out);

}  // namespace tqllm::fitq
