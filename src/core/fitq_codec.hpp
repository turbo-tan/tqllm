#pragma once

#include "fitq_file.hpp"

namespace tqllm::fitq {

// Codec calls have no shared mutable state. Input views must remain valid during
// the call; concurrent callers must use separate output buffers.

// Immutable coding parameters (FORMAT.md section 6.1).
struct CodeType {
    std::string_view name;
    unsigned state_bits, step_bits, fine_bits, coarse_scale, fine_scale;
    float centre;
    unsigned nibbles;
};

const CodeType * find_code(std::string_view name);
// Ring lengths are 32, 64, ..., 256. A row is full rings and an optional tail.
size_t ring_bytes(const CodeType & code, size_t values);
size_t row_stream_bytes(const CodeType & code, size_t width);

// Decode one tile or row piece to unsigned q values; values.size() gives the
// ring length. stream is little-endian, and unused pad bits must be zero.
void decode_ring(std::string_view code, Bytes stream, std::span<uint8_t> values);

// Decode one row of a validated File record (packed, plain8, int8row or
// packedrow) to fp32. Matrix rows are in the stored, possibly rotated basis.
// The output must match the row width; exact tensors remain raw byte views.
void decode_row(const Record & record, size_t row, std::span<float> output);
// Positioned row decoders for host tables read by file offset.
void decode_packed_row(const Record & record, Bytes scale, Bytes stream, std::span<float> output);
void decode_int8_row(const Record & record, Bytes scale, Bytes u8, std::span<float> output);
void decode_exact_row(const Record & record, Bytes raw, std::span<float> output);

// Decode stored sign words to one byte per coordinate (1 = negative).
void unpack_signs(Bytes bits, std::span<uint8_t> negative);

enum class Rotation { forward, inverse };
// In-place normalized Sylvester Hadamard blocks in fp64, with signs before
// the transform (forward) or after it (inverse). Block 1 takes no signs.
void rotate(std::span<double> values, size_t block, Bytes negative, Rotation direction);

// Convert caller-decoded rotated matrix rows to the original basis in place
// (section 7.4). first_row and row count must align to rot_out, and each row
// includes every column. Uses fp64 scratch for one output block at a time.
void reconstruct_original(const File & file, std::string_view name, size_t first_row, std::span<float> rows);

// Extract a subset of rows (in caller order) from an unrotated-output plain8
// FitqMat payload, e.g. to build a draft-vocabulary sub-head for MTP.
std::vector<char> slice_plain8_rows(std::span<const char> raw, std::span<const uint32_t> ids);

// Pack a validated File matrix record (packed or plain8) into the FitqMat host
// payload consumed by WeightFormat::load() and decode_mat_original().
std::vector<char> pack_matrix_payload(const File & file, const Record & record);

// Decode a dense FitqMat host payload (FITQ 1.0 codes 0..7 or FITQ 2.0 codes fq0p5..fq6 / plain8)
// to original-basis FP32 rows [rows][cols] on the CPU (FORMAT.md section 7.4).
void decode_mat_original(uint8_t expected_code, std::span<const char> raw, int64_t rows, int64_t cols, float * dst);

// FITQ 2.0 ring & table-row decoders (fq0p5..fq6, packedrow, int8row; FORMAT.md sections 2-3).
void decode_ring_v2(uint8_t code, Bytes stream, std::span<uint8_t> values);
void decode_packedrow_v2(uint8_t code, float unit, Bytes scale_f16, Bytes streams, std::span<float> output);
void decode_int8row_v2(Bytes scale_f16, Bytes u8, std::span<float> output);

// Normative FITQ 2.0 Block-128 A8 matrix-vector product y = W * x on the CPU (all 15 fq codes + plain8):
// rounds x to BF16, applies optional in_signs + FWHT-128 (when rot_in == 128), quantizes each 128-block
// to symmetric int8 (amax/127), accumulates exact int32 tile dots with factored centre correction into FP32,
// scales by unit * s_row_f32, and applies FWHT-128 + out_signs when rot_out == 128.
void fitq2_a8_block128_matvec(std::span<const char> raw, const float * x, float * y, int64_t rows, int64_t cols);

namespace detail {
// Shared by the container's full scan and the codec's on-demand checks.
size_t sign_bytes(size_t count);
bool zero_sign_padding(Bytes bits, size_t count);
bool valid_row_scale(uint16_t half);
bool zero_ring_padding(const CodeType & code, Bytes stream, size_t values);
bool zero_ring_padding_v2(uint8_t code, Bytes stream, size_t values);
} // namespace detail

} // namespace tqllm::fitq
