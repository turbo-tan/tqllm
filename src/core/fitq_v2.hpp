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
    uint8_t code = 0;          // 3 (fq3p5), 5 (fq5), or kFitqCodeFq6 (8)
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

struct V2Sign {
    uint32_t n = 0;
    std::string part_bits;      // safetensors key for U32 [n/32]
};

struct V2Manifest {
    std::unordered_map<std::string, V2Packed> packed;
    std::unordered_map<std::string, V2Sign> signs;

    const V2Packed * find_packed(const std::string & name) const;
    const V2Sign * find_sign(const std::string & name) const;
};

struct V2MatParts {
    FitqMat hdr{};
    SafeTensor in_signs;
    SafeTensor s_row;
    SafeTensor out_signs;  // bytes == 0 when rot_out == 1
    SafeTensor streams;
    uint64_t payload_bytes = 0;  // header + parts (unpadded)
};

// True when `dir` contains a regular `fitq_manifest.json` file.
bool is_fitq2_folder(const std::filesystem::path & dir);

// Fast streaming parser for `dir / "fitq_manifest.json"`.
// Validates format=="FITQ", version==2, tile_order=="input_major", and every packed/signs record.
V2Manifest parse_fitq2_manifest(const std::filesystem::path & dir);

// Maps FITQ 2.0 code id (3/5/8) to its dense GgmlType (GGML_FITQ2_FQ3P5/FQ5/FQ6).
uint32_t fitq2_dense_gguf_type(uint8_t code);

// 64-byte aligned uniform expert slot byte size for a validated FITQ 2.0 header.
uint32_t fitq2_slot_bytes(const FitqMat & hdr);

// Resolve safetensors entries and build a validated FitqMat header for one packed record.
V2MatParts resolve_fitq2_parts(const V2Manifest & manifest,
                               const std::string & name,
                               const V2Packed & rec,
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

// Permute 128-aligned row and/or column blocks of a validated FITQ 2.0 FitqMat payload.
// `row_order` / `col_order` map output block j -> source block order[j] of size `block` starting at `offset`.
std::vector<char> reorder_fitq2_payload(std::span<const char> raw,
                                        const std::vector<uint32_t> & row_order, uint64_t row_block, uint64_t row_offset,
                                        const std::vector<uint32_t> & col_order, uint64_t col_block, uint64_t col_offset);

// Vertically concatenate >= 2 validated dense FITQ 2.0 FitqMat payloads (slot_bytes == 0) that share identical
// code, cols, rot_in_log2, rot_out_log2, flags, unit, centre, and input sign bits.
// Safe even if any part aliases `out`. Returns false (clearing `out`) if invalid, incompatible, or overflowing 32-bit header fields.
bool try_concat_fitq2_dense_payloads(std::span<const std::span<const char>> parts,
                                     std::vector<char> & out);

}  // namespace tqllm::fitq
