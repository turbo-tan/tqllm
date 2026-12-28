#include "fitq_codec.hpp"

#include "fitq_v2.hpp"
#include "fitq_bits.hpp"
#include "fitq_mat.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace tqllm::fitq {
namespace {

uint32_t state_window(Bytes stream, unsigned bits, unsigned end, unsigned state_bits) {
    unsigned pos = (end + bits - state_bits) % bits;
    if ((bits & 31u) == 0 && bits >= 32u) {
        const unsigned wc = bits >> 5;
        const unsigned w0 = pos >> 5;
        const unsigned w1 = (w0 + 1u == wc) ? 0u : (w0 + 1u);
        const unsigned sh = pos & 31u;
        const uint32_t lo = detail::load_le<uint32_t>(stream.data() + 4u * w0);
        const uint32_t combined = sh ? ((lo << sh) | (detail::load_le<uint32_t>(stream.data() + 4u * w1) >> (32u - sh))) : lo;
        return combined >> (32u - state_bits);
    }
    uint32_t state = 0;
    for (unsigned i = 0; i < state_bits; ++i) {
        const auto word = detail::load_le<uint32_t>(stream.data() + 4 * (pos / 32));
        state = (state << 1) | ((word >> (31 - pos % 32)) & 1);
        if (++pos == bits) pos = 0;
    }
    return state;
}

uint32_t syav(uint32_t state, unsigned phase) {
    const uint32_t mixed = state * fitq_mix(phase);
    return (mixed & 0x87878787u) * 0x11u + mixed;
}

// Section 6.3: each word contains four byte lanes, one per output value.
uint32_t fine_word(Bytes fine, unsigned step, unsigned bits) {
    const auto word = [&](unsigned index) { return detail::load_le<uint32_t>(fine.data() + 4 * index); };
    if (bits != 3) {
        const unsigned steps_per_word = 8 / bits;
        const unsigned shift = (step % steps_per_word) * bits;
        const uint32_t mask = ((1u << bits) - 1) * 0x01010101u;
        return (word(step / steps_per_word) >> shift) & mask;
    }
    const unsigned group = 3 * (step / 8), index = step % 8;
    if (index < 6) return (word(group + index / 2) >> (3 * (index % 2))) & 0x07070707u;
    const uint32_t middle = word(group + 1);
    if (index == 6) return ((word(group) >> 6) & 0x03030303u) | ((middle >> 4) & 0x04040404u);
    return ((middle >> 7) & 0x01010101u) | ((word(group + 2) >> 5) & 0x06060606u);
}

uint32_t split_word(const CodeType & code, uint32_t state, unsigned step, Bytes fine) {
    constexpr uint32_t nibbles = 0x0f0f0f0fu;
    const unsigned phase = step % 4;
    const uint32_t a = state * fitq_split_lo(phase);
    uint32_t coarse = (a & nibbles) + ((a >> 4) & nibbles);
    const uint32_t b = code.nibbles > 2 ? state * fitq_split_hi(phase) : 0u;
    coarse += b & nibbles;
    if (code.nibbles > 3) coarse += (b >> 4) & nibbles;
    return code.coarse_scale * coarse + code.fine_scale * fine_word(fine, step, code.fine_bits);
}

void decode_steps(const CodeType & code, Bytes stream, size_t length, size_t first_step,
                  std::span<uint8_t> values) {
    const unsigned coarse_step = code.step_bits - 4 * code.fine_bits;
    const unsigned bits = unsigned(length / 4) * coarse_step;
    const Bytes fine = stream.subspan(4 * ((bits + 31) / 32));
    for (size_t i = 0; i < values.size() / 4; ++i) {
        const unsigned step = unsigned(first_step + i);
        const uint32_t state = state_window(stream, bits, (step + 1) * coarse_step, code.state_bits);
        const uint32_t word = code.fine_bits ? split_word(code, state, step, fine) : syav(state, step % 4);
        for (unsigned lane = 0; lane < 4; ++lane) values[4 * i + lane] = uint8_t(word >> (8 * lane));
    }
}

void decode_steps_v2(uint8_t code, Bytes stream, size_t nvals, std::span<uint8_t> values) {
    const FitqCodeParams p = fitq_code_params(code);
    const unsigned V = p.vec_len;
    const unsigned ks_c = unsigned(p.step_bits) - V * unsigned(p.fine_bits);
    const unsigned ns = unsigned(nvals / V);
    const unsigned bits = ns * ks_c;
    const unsigned wc = (bits + 31u) / 32u;
    const Bytes fine = stream.subspan(4u * wc);
    const unsigned nq = V / 4u;
    for (unsigned step = 0; step < ns; ++step) {
        const uint32_t state = state_window(stream, bits, (step + 1u) * ks_c, p.state_bits);
        const unsigned phase = step & 3u;
        const uint32_t A = state * fitq_split_lo(phase);
        const uint32_t B = (p.family == FitqCodeFamily::Q2 && nq > 1u) ||
                           p.family == FitqCodeFamily::Q3 || p.family == FitqCodeFamily::Q4
                           ? (state * fitq_split_hi(phase))
                           : 0u;
        const uint32_t fw = p.fine_bits ? fine_word(fine, step, p.fine_bits) : 0u;
        auto nibble_sum = [](uint32_t x) -> uint32_t { return (x & 0x0f0f0f0fu) + ((x >> 4) & 0x0f0f0f0fu); };
        for (unsigned qi = 0; qi < nq; ++qi) {
            uint32_t cw = 0u;
            switch (p.family) {
                case FitqCodeFamily::V16Lin:
                    cw = (A >> (2u * qi)) & 0x03030303u;
                    break;
                case FitqCodeFamily::V16Tern: {
                    const uint32_t S = A - ((A >> 1) & 0x55555555u);
                    cw = (S >> (2u * qi)) & 0x03030303u;
                    break;
                }
                case FitqCodeFamily::U4V8:
                    cw = (A >> (4u * qi)) & 0x0f0f0f0fu;
                    break;
                case FitqCodeFamily::Q2:
                    cw = nibble_sum(qi == 0u ? A : B);
                    break;
                case FitqCodeFamily::Q3:
                    cw = nibble_sum(A) + (B & 0x0f0f0f0fu);
                    break;
                case FitqCodeFamily::Q4:
                    cw = nibble_sum(A) + nibble_sum(B);
                    break;
                default:
                    detail::refuse("code", "invalid FITQ 2.0 code family");
            }
            const uint32_t word = p.fine_bits ? (uint32_t(p.coarse_scale) * cw + uint32_t(p.fine_scale) * fw) : cw;
            const size_t base = size_t(step) * V + 4u * qi;
            for (unsigned lane = 0; lane < 4u; ++lane) values[base + lane] = uint8_t(word >> (8u * lane));
        }
    }
}

void unpack_sign_bits(Bytes bits, std::span<uint8_t> negative, std::string_view field) {
    if (bits.size() != detail::sign_bytes(negative.size())) detail::refuse(field, "wrong sign byte count");
    if (!detail::zero_sign_padding(bits, negative.size())) detail::refuse(field, "non-zero unused sign bits");
    // LE words with low-coordinate bits first are also low-coordinate bytes first.
    for (size_t i = 0; i < negative.size(); ++i) negative[i] = (bits[i / 8] >> (i % 8)) & 1;
}

void hadamard(std::span<double> values, size_t block) {
    const double divisor = std::sqrt(double(block));
    for (size_t start = 0; start < values.size(); start += block) {
        auto x = values.subspan(start, block);
        for (size_t half = 1; half < block; half *= 2) {
            for (size_t base = 0; base < block; base += 2 * half) {
                for (size_t j = base; j < base + half; ++j) {
                    const double a = x[j], b = x[j + half];
                    x[j] = a + b;
                    x[j + half] = a - b;
                }
            }
        }
        for (double & v : x) v /= divisor;
    }
}

void apply_signs(std::span<double> values, Bytes negative) {
    for (size_t i = 0; i < negative.size(); ++i) {
        if (negative[i]) values[i] = -values[i];
    }
}

float decode_valid_half(uint16_t half) {
    const int exponent = (half >> 10) & 31;
    const unsigned fraction = half & 1023;
    const float value = exponent ? std::ldexp(float(1024 + fraction), exponent - 25) : std::ldexp(float(fraction), -24);
    return (half & 0x8000) ? -value : value;
}

float row_scale(const Record & record, std::string_view part, Bytes bytes) {
    const uint16_t half = detail::load_le<uint16_t>(bytes.data());
    if (!detail::valid_row_scale(half)) {
        detail::refuse("tensors." + record.name + ".parts." + std::string(part), "non-finite or zero row scale");
    }
    return decode_valid_half(half);
}

void scale_values(const Record & record, Bytes values, float scale, std::span<float> output) {
    for (size_t i = 0; i < values.size(); ++i) {
        const float normalized = (float(values[i]) - record.centre) * record.unit;
        output[i] = normalized * scale;
    }
}

void reconstruct_blocks(std::span<float> rows, size_t width, size_t rot_in, size_t rot_out,
                        Bytes in_signs, Bytes out_signs, size_t first_row) {
    const size_t count = rows.size() / width;
    if (rows.empty() || (rot_in == 1 && rot_out == 1)) return;
    std::vector<double> scratch(rot_out * width), column(rot_out);
    for (size_t base = 0; base < count; base += rot_out) {
        auto tile = rows.subspan(base * width, scratch.size());
        std::ranges::copy(tile, scratch.begin());
        if (rot_in > 1) {
            for (size_t r = 0; r < rot_out; ++r) {
                auto row = std::span(scratch).subspan(r * width, width);
                hadamard(row, rot_in);
                apply_signs(row, in_signs);
            }
        }
        if (rot_out > 1) {
            const auto signs = out_signs.subspan(first_row + base, rot_out);
            for (size_t c = 0; c < width; ++c) {
                for (size_t r = 0; r < rot_out; ++r) column[r] = scratch[r * width + c];
                hadamard(column, rot_out);
                apply_signs(column, signs);
                for (size_t r = 0; r < rot_out; ++r) scratch[r * width + c] = column[r];
            }
        }
        std::ranges::copy(scratch, tile.begin()); // sole narrowing, after both fp64 transforms
    }
}

constexpr CodeType to_code_type(const FitqCodeSpec & s) {
    return {s.name, s.state_bits, s.step_bits, s.fine_bits, s.coarse_scale, s.fine_scale, s.centre, s.nibbles};
}

constexpr std::array<CodeType, 7> make_code_table() {
    std::array<CodeType, 7> out{};
    for (size_t i = 0; i < 7; ++i) out[i] = to_code_type(kFitqCodes[i]);
    return out;
}
constexpr auto kCodeTable = make_code_table();

float round_bf16_f32(float x) {
    if (std::isnan(x)) return std::bit_cast<float>(0x7fc00000u);
    uint32_t u = std::bit_cast<uint32_t>(x);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    return std::bit_cast<float>(u);
}

// IEEE round-to-nearest-even int8 quantization in [-127, 127], independent of ambient fesetround.
int8_t round_rn_i8_clamped(float v) {
    if (std::isnan(v)) return 0;
    const float c = std::clamp(v, -127.0f, 127.0f);
    const float f = std::floor(c);
    const float diff = c - f;
    int q = int(f);
    if (diff > 0.5f || (diff == 0.5f && (q & 1) != 0)) ++q;
    return int8_t(std::clamp(q, -127, 127));
}

void fwht128_f32(float * x) {
    for (int half = 1; half < 128; half <<= 1) {
        for (int base = 0; base < 128; base += half << 1) {
            for (int j = base; j < base + half; ++j) {
                const float a = x[j], b = x[j + half];
                x[j] = a + b;
                x[j + half] = a - b;
            }
        }
    }
}

struct ParsedFitq2Payload {
    FitqMat hdr{};
    size_t tile_bytes = 0;
    Bytes streams;
    std::vector<uint8_t> in_signs;
    std::vector<uint8_t> out_signs;
    std::vector<float> row_scales;
};

ParsedFitq2Payload parse_fitq2_payload(std::span<const char> raw, int64_t rows, int64_t cols,
                                       int expected_code, const char * prefix) {
    if (rows <= 0 || cols <= 0) throw std::runtime_error(std::string(prefix) + ": invalid shape");
    const FitqMat hdr = validate_fitq2_header(raw, rows, cols, expected_code, -1, prefix);
    const bool plain8 = hdr.code == kFitqCodePlain8;
    const size_t rot_in = size_t(1) << hdr.rot_in_log2;
    const size_t rot_out = size_t(1) << hdr.rot_out_log2;
    const uint64_t stream_off = fitq_stream_offset(hdr, hdr.slot_bytes != 0);
    const auto * base = reinterpret_cast<const uint8_t *>(raw.data());
    const Bytes in_bits(base + sizeof hdr, hdr.sign_bytes);
    const Bytes scales_f32(base + sizeof hdr + hdr.sign_bytes, hdr.row_scale_bytes);
    const Bytes out_bits(base + sizeof hdr + hdr.sign_bytes + hdr.row_scale_bytes, hdr.out_sign_bytes);

    ParsedFitq2Payload out;
    out.hdr = hdr;
    out.tile_bytes = plain8 ? 0u : size_t(fitq_tile_bytes(hdr.code));
    out.streams = Bytes(base + stream_off, hdr.stream_bytes);
    if (rot_in > 1) {
        out.in_signs.resize(size_t(cols));
        unpack_sign_bits(in_bits, out.in_signs, "in_signs");
    }
    if (rot_out > 1) {
        out.out_signs.resize(size_t(rows));
        unpack_sign_bits(out_bits, out.out_signs, "out_signs");
    }
    out.row_scales.resize(size_t(rows));
    for (int64_t r = 0; r < rows; ++r) {
        const uint32_t bits = detail::load_le<uint32_t>(scales_f32.data() + 4 * size_t(r));
        if (!fitq2_valid_f32_scale_bits(bits))
            throw std::runtime_error(std::string(prefix) + ": invalid F32 row scale");
        out.row_scales[size_t(r)] = std::bit_cast<float>(bits);
    }
    return out;
}

bool zero_coarse_pad_v2(uint8_t code, Bytes stream, uint32_t nvals, uint32_t wc) noexcept {
    const FitqCodeParams p = fitq_code_params(code);
    const uint32_t ns = nvals / uint32_t(p.vec_len);
    const uint32_t ks_c = uint32_t(p.step_bits) - uint32_t(p.vec_len) * uint32_t(p.fine_bits);
    const uint32_t cpad = 32u * wc - ns * ks_c;
    if (cpad == 0u) return true;
    const uint32_t last_c = detail::load_le<uint32_t>(stream.data() + 4u * size_t(wc - 1u));
    return (last_c & ((1u << cpad) - 1u)) == 0u;
}

float decode_f16_scale(Bytes scale_f16, std::string_view field) {
    const uint16_t half = detail::load_le<uint16_t>(scale_f16.data());
    if (!detail::valid_row_scale(half)) detail::refuse(field, "non-finite or zero F16 row scale");
    return decode_valid_half(half);
}

} // namespace

const CodeType * find_code(std::string_view name) {
    for (const auto & type : kCodeTable) {
        if (type.name == name) return &type;
    }
    return nullptr;
}

size_t ring_bytes(const CodeType & code, size_t values) {
    if (values == 0 || values > 256 || values % 32 != 0) detail::refuse("ring length", "expected 32..256 by 32");
    return ((values / 4 * code.step_bits + 31) / 32) * 4;
}

size_t row_stream_bytes(const CodeType & code, size_t width) {
    if (!width || width % 32 != 0) detail::refuse("shape", "packedrow width must be a positive multiple of 32");
    const size_t tail = width % 256;
    return width / 256 * ring_bytes(code, 256) + (tail ? ring_bytes(code, tail) : 0);
}

void decode_ring(std::string_view name, Bytes stream, std::span<uint8_t> values) {
    const auto * code = find_code(name);
    if (!code) detail::refuse("code", "unknown code type " + std::string(name));
    if (stream.size() != ring_bytes(*code, values.size())) detail::refuse("stream size", "does not match ring length");
    if (!detail::zero_ring_padding(*code, stream, values.size())) detail::refuse("stream", "non-zero pad bits");
    decode_steps(*code, stream, values.size(), 0, values);
}

void decode_row(const Record & record, size_t row, std::span<float> output) {
    const bool matrix = record.kind == "packed" || record.kind == "plain8";
    if (!matrix && record.kind != "int8row" && record.kind != "packedrow") {
        detail::refuse("tensors." + record.name + ".kind", "expected a matrix or row table");
    }
    const size_t width = record.shape[1];
    if (row >= record.shape[0] || output.size() != width) {
        detail::refuse("tensors." + record.name + ".shape", "row or output width out of bounds");
    }
    const auto part = matrix ? "s_row" : "scale";
    const auto scale_bits = record.part(part).subspan(2 * row, 2);
    if (record.kind == "packedrow") {
        const size_t stride = row_stream_bytes(*find_code(record.code), width);
        decode_packed_row(record, scale_bits, record.part("streams").subspan(row * stride, stride), output);
        return;
    }
    const float scale = row_scale(record, part, scale_bits);
    if (record.kind == "plain8" || record.kind == "int8row") {
        scale_values(record, record.part("u8").subspan(row * width, width), scale, output);
        return;
    }

    const auto & code = *find_code(record.code);
    const auto streams = record.part("streams");
    std::array<uint8_t, 256> values;
    // Only decode the four steps for this row in each 16x16 tile.
    const size_t tile_bytes = ring_bytes(code, 256);
    const size_t row_start = (row / 16) * (width / 16) * tile_bytes;
    auto tile_row = std::span(values).first(16);
    for (size_t col = 0; col < width; col += 16) {
        const auto tile = streams.subspan(row_start + (col / 16) * tile_bytes, tile_bytes);
        decode_steps(code, tile, 256, (row % 16) * 4, tile_row);
        scale_values(record, tile_row, scale, output.subspan(col, 16));
    }
}

void decode_packed_row(const Record & record, Bytes scale_bits, Bytes packed, std::span<float> output) {
    const auto & code = *find_code(record.code);  // validated File record
    const size_t width = record.shape[1], tail = width % 256;
    if (scale_bits.size() != 2 || packed.size() != row_stream_bytes(code, width) || output.size() != width)
        detail::refuse("tensors." + record.name, "wrong packedrow byte count or output width");
    const float scale = row_scale(record, "scale", scale_bits);
    std::array<uint8_t, 256> values;
    if (tail && !detail::zero_ring_padding(code, packed.last(ring_bytes(code, tail)), tail)) {
        detail::refuse("tensors." + record.name + ".parts.streams", "non-zero packedrow tail pad bits");
    }
    for (size_t col = 0, offset = 0; col < width; col += 256) {
        const size_t count = std::min<size_t>(256, width - col);
        const size_t bytes = ring_bytes(code, count);
        auto piece = std::span(values).first(count);
        decode_steps(code, packed.subspan(offset, bytes), count, 0, piece);
        scale_values(record, piece, scale, output.subspan(col, count));
        offset += bytes;
    }
}

void decode_int8_row(const Record & record, Bytes scale_bits, Bytes u8, std::span<float> output) {
    if (record.kind != "int8row" || record.shape.size() != 2)
        detail::refuse("tensors." + record.name + ".kind", "expected a 2-D int8row table");
    const size_t width = record.shape[1];
    if (scale_bits.size() != 2 || u8.size() != width || output.size() != width)
        detail::refuse("tensors." + record.name, "wrong int8row byte count or output width");
    scale_values(record, u8, row_scale(record, "scale", scale_bits), output);
}

void decode_exact_row(const Record & record, Bytes raw, std::span<float> output) {
    if (record.kind != "exact" || record.shape.size() != 2)
        detail::refuse("tensors." + record.name + ".kind", "expected a 2-D exact table");
    const size_t width = record.shape[1];
    if (output.size() != width)
        detail::refuse("tensors." + record.name, "wrong exact row output width");
    if (record.dtype == "BF16") {
        if (raw.size() % 2 != 0 || raw.size() / 2 != width)
            detail::refuse("tensors." + record.name, "wrong BF16 row byte count");
        for (size_t i = 0; i < width; ++i)
            output[i] = std::bit_cast<float>(uint32_t(detail::load_le<uint16_t>(raw.data() + 2 * i)) << 16);
        return;
    }
    if (record.dtype == "F16") {
        if (raw.size() % 2 != 0 || raw.size() / 2 != width)
            detail::refuse("tensors." + record.name, "wrong F16 row byte count");
        for (size_t i = 0; i < width; ++i) {
            const uint16_t h = detail::load_le<uint16_t>(raw.data() + 2 * i);
            const int exp = (h >> 10) & 31;
            const unsigned frac = h & 1023;
            if (exp == 31) {
                const uint32_t bits = (uint32_t(h >> 15) << 31) | 0x7f800000u | (frac << 13);
                output[i] = std::bit_cast<float>(bits);
            } else {
                output[i] = decode_valid_half(h);
            }
        }
        return;
    }
    if (record.dtype == "F32") {
        if (raw.size() % 4 != 0 || raw.size() / 4 != width)
            detail::refuse("tensors." + record.name, "wrong F32 row byte count");
        for (size_t i = 0; i < width; ++i)
            output[i] = std::bit_cast<float>(detail::load_le<uint32_t>(raw.data() + 4 * i));
        return;
    }
    detail::refuse("tensors." + record.name + ".dtype", "expected exact BF16, F16, or F32");
}

void unpack_signs(Bytes bits, std::span<uint8_t> negative) {
    unpack_sign_bits(bits, negative, "signs");
}

void rotate(std::span<double> values, size_t block, Bytes negative, Rotation direction) {
    if (!std::has_single_bit(block) || values.size() % block != 0) {
        detail::refuse("rotation block", "expected a power of two dividing vector length");
    }
    if (negative.size() != (block == 1 ? 0 : values.size()) ||
        std::ranges::any_of(negative, [](uint8_t sign) { return sign > 1; })) {
        detail::refuse("signs", "wrong sign vector length or value");
    }
    if (block == 1) return;
    if (direction == Rotation::forward) apply_signs(values, negative);
    hadamard(values, block);
    if (direction == Rotation::inverse) apply_signs(values, negative);
}

void reconstruct_original(const File & file, std::string_view name, size_t first_row, std::span<float> rows) {
    const auto & record = file.record(name);
    const std::string field = "tensors." + record.name;
    if (record.kind != "packed" && record.kind != "plain8") detail::refuse(field + ".kind", "expected a matrix");
    const size_t width = record.shape[1], block = record.rot_out;
    const size_t count = rows.size() / width;
    if (rows.size() % width || first_row > record.shape[0] || count > record.shape[0] - first_row) {
        detail::refuse(field + ".shape", "row range or width out of bounds");
    }
    if (first_row % block || count % block) detail::refuse(field + ".rot_out", "row range must align to output block");
    if (rows.empty() || (record.rot_in == 1 && block == 1)) return;

    std::vector<uint8_t> in_signs, out_signs;
    if (record.sign_in) {
        in_signs.resize(width);
        const auto & sign = file.record(*record.sign_in);
        unpack_sign_bits(sign.part("bits"), in_signs, "tensors." + sign.name + ".parts.bits");
    }
    if (block > 1) {
        out_signs.resize(record.shape[0]);
        unpack_sign_bits(record.part("out_signs"), out_signs, field + ".parts.out_signs");
    }
    reconstruct_blocks(rows, width, record.rot_in, block, in_signs, out_signs, first_row);
}

std::vector<char> pack_matrix_payload(const File & file, const Record & record) {
    const std::string field = "tensors." + record.name;
    const bool plain8 = record.kind == "plain8";
    if (!plain8 && record.kind != "packed") detail::refuse(field + ".kind", "expected a packed or plain8 matrix");
    if (record.shape.size() != 2 || record.shape[0] == 0 || record.shape[1] == 0 ||
        record.shape[0] > std::numeric_limits<uint32_t>::max() ||
        record.shape[1] > std::numeric_limits<uint32_t>::max()) {
        detail::refuse(field + ".shape", "invalid matrix dimensions");
    }
    uint8_t code = kFitqCodePlain8;
    if (!plain8) {
        const auto it = std::ranges::find(kFitqCodes, record.code, &FitqCodeSpec::name);
        if (it == std::end(kFitqCodes)) detail::refuse(field + ".code", "unknown FITQ code");
        code = uint8_t(it - std::begin(kFitqCodes));
    }
    Bytes in_signs{};
    if (record.sign_in) {
        const auto & sign = file.record(*record.sign_in);
        in_signs = sign.part("bits");
        if (!detail::zero_sign_padding(in_signs, record.shape[1])) {
            detail::refuse("tensors." + sign.name + ".parts.bits", "non-zero unused sign bits");
        }
    }
    const Bytes scales = record.part("s_row");
    for (size_t i = 0; i < scales.size(); i += 2) {
        if (!detail::valid_row_scale(detail::load_le<uint16_t>(scales.data() + i))) {
            detail::refuse(field + ".parts.s_row", "non-finite or zero row scale");
        }
    }
    const Bytes out_signs = record.rot_out > 1 ? record.part("out_signs") : Bytes{};
    if (record.rot_out > 1 && !detail::zero_sign_padding(out_signs, record.shape[0])) {
        detail::refuse(field + ".parts.out_signs", "non-zero unused sign bits");
    }
    const Bytes streams = record.part(plain8 ? "u8" : "streams");
    auto u32 = [&](size_t n, std::string_view part) -> uint32_t {
        if (n > std::numeric_limits<uint32_t>::max()) detail::refuse(field + "." + std::string(part), "exceeds 32-bit header");
        return uint32_t(n);
    };
    FitqMat hdr{};
    hdr.code = code;
    hdr.rot_in_log2 = uint8_t(std::countr_zero(record.rot_in));
    hdr.rot_out_log2 = uint8_t(std::countr_zero(record.rot_out));
    hdr.flags = uint8_t(2 * bool(record.sign_in) + (record.rot_out > 1));
    hdr.rows = uint32_t(record.shape[0]);
    hdr.cols = uint32_t(record.shape[1]);
    hdr.sign_bytes = u32(in_signs.size(), "sign_in");
    hdr.row_scale_bytes = u32(scales.size(), "s_row");
    hdr.out_sign_bytes = u32(out_signs.size(), "out_signs");
    hdr.stream_bytes = u32(streams.size(), plain8 ? "u8" : "streams");
    hdr.slot_bytes = 0;
    hdr.unit = record.unit;
    hdr.centre = record.centre;
    std::vector<char> out(size_t(fitq_stream_offset(hdr, false) + hdr.stream_bytes));
    size_t off = 0;
    auto put = [&](const void * src, size_t n) {
        if (n) std::memcpy(out.data() + off, src, n);
        off += n;
    };
    put(&hdr, sizeof hdr);
    put(in_signs.data(), in_signs.size());
    put(scales.data(), scales.size());
    put(out_signs.data(), out_signs.size());
    put(streams.data(), streams.size());
    return out;
}

void decode_mat_original(uint8_t expected_code, std::span<const char> raw, int64_t rows, int64_t cols, float * dst) {
    const auto invalid = [](const char * what) { throw std::runtime_error(std::string("FITQ host dequant: invalid ") + what); };
    if (!dst || rows <= 0 || cols <= 0) invalid("arguments");
    FitqMat hdr{};
    if (raw.size() < sizeof hdr) invalid("header size");
    std::memcpy(&hdr, raw.data(), sizeof hdr);
    if (hdr.magic != FitqMat{}.magic) invalid("magic");
    if ((hdr.flags & kFitqV2Flags) != 0) {
        const auto p = parse_fitq2_payload(raw, rows, cols, int(expected_code), "FITQ host dequant");
        const size_t rot_in = size_t(1) << p.hdr.rot_in_log2;
        const size_t rot_out = size_t(1) << p.hdr.rot_out_log2;
        if (p.hdr.code == kFitqCodePlain8) {
            for (int64_t r = 0; r < rows; ++r) {
                const float scale = p.row_scales[size_t(r)];
                const size_t row_off = size_t(r) * size_t(cols);
                for (int64_t c = 0; c < cols; ++c) {
                    dst[row_off + size_t(c)] = ((float(p.streams[row_off + size_t(c)]) - 128.0f) * p.hdr.unit) * scale;
                }
            }
        } else {
            std::array<uint8_t, 256> tile;
            const size_t nt = size_t(rows) / 16u;
            for (size_t cb = 0; cb < size_t(cols); cb += 16u) {
                for (size_t rb = 0; rb < size_t(rows); rb += 16u) {
                    const size_t idx = ((cb / 16u) * nt + (rb / 16u)) * p.tile_bytes;
                    decode_steps_v2(p.hdr.code, p.streams.subspan(idx, p.tile_bytes), 256, tile);
                    for (size_t i = 0; i < 16u; ++i) {
                        const float scale = p.row_scales[rb + i];
                        float * out_row = dst + (rb + i) * size_t(cols) + cb;
                        for (size_t j = 0; j < 16u; ++j) {
                            out_row[j] = ((float(tile[16u * i + j]) - p.hdr.centre) * p.hdr.unit) * scale;
                        }
                    }
                }
            }
        }
        reconstruct_blocks({dst, size_t(rows) * size_t(cols)}, size_t(cols), rot_in, rot_out,
                           p.in_signs, p.out_signs, 0);
        return;
    }
    if (hdr.code > kFitqCodePlain8 || hdr.code != expected_code) invalid("code");
    const bool plain8 = hdr.code == kFitqCodePlain8;
    if (hdr.rows != uint64_t(rows) || (!plain8 && rows % 16)) invalid("rows");
    if (hdr.cols != uint64_t(cols) || cols % 16) invalid("cols");
    if (hdr.rot_in_log2 > kFitqMaxRotInLog2 || hdr.rot_out_log2 > kFitqMaxRotOutLog2 || hdr.slot_bytes != 0)
        invalid("header");
    for (uint32_t r : hdr.reserved) if (r != 0) invalid("reserved");
    const size_t rot_in = size_t(1) << hdr.rot_in_log2;
    const size_t rot_out = size_t(1) << hdr.rot_out_log2;
    if (size_t(cols) % rot_in || size_t(rows) % rot_out) invalid("rotation block");
    if (hdr.flags != unsigned(2 * (rot_in > 1) + (rot_out > 1))) invalid("flags");
    if (hdr.sign_bytes != (rot_in > 1 ? detail::sign_bytes(size_t(cols)) : 0)) invalid("sign_bytes");
    if (hdr.out_sign_bytes != (rot_out > 1 ? detail::sign_bytes(size_t(rows)) : 0)) invalid("out_sign_bytes");
    if (hdr.row_scale_bytes != uint64_t(rows) * 2) invalid("row_scale_bytes");
    if (!std::isfinite(hdr.unit) || hdr.unit <= 0 || (plain8 && hdr.unit != 1.f)) invalid("unit");
    if (!std::isfinite(hdr.centre) || hdr.centre != fitq_code_centre(hdr.code)) invalid("centre");
    const CodeType * code = plain8 ? nullptr : &kCodeTable[hdr.code];
    const size_t tile_bytes = plain8 ? 0 : ring_bytes(*code, 256);
    const uint64_t expected_streams = plain8 ? uint64_t(rows) * uint64_t(cols)
                                             : (uint64_t(rows) / 16) * (uint64_t(cols) / 16) * tile_bytes;
    if (hdr.stream_bytes != expected_streams) invalid("stream_bytes");
    const uint64_t stream_off = fitq_stream_offset(hdr, false);
    if (stream_off > raw.size() || hdr.stream_bytes != raw.size() - stream_off) invalid("payload size");

    const auto * base = reinterpret_cast<const uint8_t *>(raw.data());
    const Bytes in_bits(base + sizeof hdr, hdr.sign_bytes);
    const Bytes scales(base + sizeof hdr + hdr.sign_bytes, hdr.row_scale_bytes);
    const Bytes out_bits(base + sizeof hdr + hdr.sign_bytes + hdr.row_scale_bytes, hdr.out_sign_bytes);
    const Bytes streams(base + stream_off, hdr.stream_bytes);

    std::vector<uint8_t> in_signs, out_signs;
    if (rot_in > 1) {
        in_signs.resize(size_t(cols));
        unpack_sign_bits(in_bits, in_signs, "in_signs");
    }
    if (rot_out > 1) {
        out_signs.resize(size_t(rows));
        unpack_sign_bits(out_bits, out_signs, "out_signs");
    }

    std::vector<float> row_scales(static_cast<size_t>(rows));
    for (int64_t r = 0; r < rows; ++r) {
        const uint16_t half = detail::load_le<uint16_t>(scales.data() + 2 * size_t(r));
        if (!detail::valid_row_scale(half)) throw std::runtime_error("FITQ host dequant: non-finite or zero row scale");
        row_scales[size_t(r)] = decode_valid_half(half);
    }

    if (plain8) {
        for (int64_t r = 0; r < rows; ++r) {
            const float scale = row_scales[size_t(r)];
            const size_t row_off = size_t(r) * size_t(cols);
            for (int64_t c = 0; c < cols; ++c) {
                dst[row_off + size_t(c)] = ((float(streams[row_off + size_t(c)]) - hdr.centre) * hdr.unit) * scale;
            }
        }
    } else {
        std::array<uint8_t, 256> tile;
        const size_t kt = size_t(cols) / 16;
        for (size_t rb = 0; rb < size_t(rows); rb += 16) {
            for (size_t cb = 0; cb < size_t(cols); cb += 16) {
                const size_t idx = ((rb / 16) * kt + cb / 16) * tile_bytes;
                decode_steps(*code, streams.subspan(idx, tile_bytes), 256, 0, tile);
                for (size_t i = 0; i < 16; ++i) {
                    const float scale = row_scales[rb + i];
                    float * out_row = dst + (rb + i) * size_t(cols) + cb;
                    for (size_t j = 0; j < 16; ++j) {
                        out_row[j] = ((float(tile[16 * i + j]) - hdr.centre) * hdr.unit) * scale;
                    }
                }
            }
        }
    }

    reconstruct_blocks({dst, size_t(rows) * size_t(cols)}, size_t(cols), rot_in, rot_out, in_signs, out_signs, 0);
}

namespace detail {
bool zero_ring_padding_v2(uint8_t code, Bytes stream, size_t nvals) {
    if (nvals > 256u) return false;
    uint32_t wc = 0u, wf = 0u;
    if (!fitq2_ring_word_counts(code, uint32_t(nvals), wc, wf)) return false;
    if (stream.size() != 4u * size_t(wc + wf)) return false;
    return zero_coarse_pad_v2(code, stream, uint32_t(nvals), wc);
}
} // namespace detail

void decode_ring_v2(uint8_t code, Bytes stream, std::span<uint8_t> values) {
    if (!fitq_is_v2_packed_code(code)) detail::refuse("code", "invalid FITQ 2.0 packed code");
    uint32_t wc = 0u, wf = 0u;
    if (values.size() > 256u || !fitq2_ring_word_counts(code, uint32_t(values.size()), wc, wf))
        detail::refuse("ring length", "invalid FITQ 2.0 ring length for code");
    if (stream.size() != 4u * size_t(wc + wf))
        detail::refuse("stream size", "does not match FITQ 2.0 ring length");
    if (!zero_coarse_pad_v2(code, stream, uint32_t(values.size()), wc))
        detail::refuse("stream", "non-zero FITQ 2.0 ring pad bits");
    decode_steps_v2(code, stream, values.size(), values);
}

void decode_packedrow_v2(uint8_t code, float unit, Bytes scale_f16, Bytes streams, std::span<float> output) {
    if (!fitq_is_v2_packed_code(code)) detail::refuse("packedrow", "invalid FITQ 2.0 packed code");
    if (!std::isfinite(unit) || unit <= 0.0f) detail::refuse("packedrow", "invalid unit");
    if (scale_f16.size() != 2u || output.empty() || output.size() > std::numeric_limits<uint32_t>::max())
        detail::refuse("packedrow", "invalid scale or output width");
    const uint32_t rw = fitq2_row_words(code, uint32_t(output.size()));
    if (rw == 0u || streams.size() != 4u * size_t(rw))
        detail::refuse("packedrow", "wrong packedrow stream byte count or width");
    const float scale = decode_f16_scale(scale_f16, "packedrow.scale");
    const float centre = fitq_code_centre(code);
    const size_t full_b = size_t(fitq_tile_bytes(code));
    std::array<uint8_t, 256> qbuf;
    size_t off = 0u;
    for (size_t col = 0u; col < output.size(); col += 256u) {
        const size_t cnt = std::min<size_t>(256u, output.size() - col);
        size_t nb = full_b;
        if (cnt < 256u) {
            uint32_t wc = 0u, wf = 0u;
            (void) fitq2_ring_word_counts(code, uint32_t(cnt), wc, wf);
            nb = 4u * size_t(wc + wf);
            if (!detail::zero_ring_padding_v2(code, streams.subspan(off, nb), uint32_t(cnt)))
                detail::refuse("packedrow", "non-zero FITQ 2.0 ring pad bits");
        }
        auto qspan = std::span(qbuf).first(cnt);
        decode_steps_v2(code, streams.subspan(off, nb), cnt, qspan);
        for (size_t i = 0u; i < cnt; ++i) output[col + i] = ((float(qspan[i]) - centre) * unit) * scale;
        off += nb;
    }
}

void decode_int8row_v2(Bytes scale_f16, Bytes u8, std::span<float> output) {
    if (scale_f16.size() != 2u || u8.size() != output.size() || output.empty())
        detail::refuse("int8row", "wrong int8row scale, u8, or output width");
    const float scale = decode_f16_scale(scale_f16, "int8row.scale");
    for (size_t i = 0u; i < output.size(); ++i) output[i] = (float(u8[i]) - 128.0f) * scale;
}

void fitq2_a8_block128_matvec(std::span<const char> raw, const float * x, float * y, int64_t rows, int64_t cols) {
    if (!x || !y || rows <= 0 || cols <= 0)
        throw std::runtime_error("FITQ2 A8 matvec: invalid arguments");
    const auto p = parse_fitq2_payload(raw, rows, cols, -1, "FITQ2 A8 matvec");
    const size_t n_blocks = size_t(cols) / 128u;
    const size_t rot_in = size_t(1) << p.hdr.rot_in_log2;
    const size_t rot_out = size_t(1) << p.hdr.rot_out_log2;
    const float gain_128 = 1.0f / std::sqrt(128.0f);
    const bool plain8 = p.hdr.code == kFitqCodePlain8;
    const bool xor_sign = fitq_v2_xor_sign(p.hdr.code);
    const float centre_shift = fitq_v2_centre_shift(p.hdr.code);

    // Block-128 A8 activation + int32 dot accumulation into FP32 in one pass per 128-block.
    std::fill_n(y, size_t(rows), 0.0f);
    std::array<float, 128> blk;
    std::array<int8_t, 128> qx;
    std::array<uint8_t, 256> tile;
    const size_t nt = size_t(rows) / 16u;

    for (size_t b = 0; b < n_blocks; ++b) {
        const size_t c0 = b * 128u;
        for (size_t i = 0; i < 128u; ++i) {
            if (!std::isfinite(x[c0 + i]))
                throw std::runtime_error("FITQ2 A8 matvec: non-finite input activation");
            float v = round_bf16_f32(x[c0 + i]);
            if (rot_in > 1) {
                v *= gain_128;
                if (p.in_signs[c0 + i]) v = -v;
            }
            blk[i] = v;
        }
        if (rot_in > 1) fwht128_f32(blk.data());
        float peak = 1e-8f;
        for (float v : blk) {
            if (!std::isfinite(v))
                throw std::runtime_error("FITQ2 A8 matvec: FWHT-128 activation overflow");
            peak = std::max(peak, std::fabs(v));
        }
        const float inv = 127.0f / peak;
        int32_t qsum = 0;
        for (size_t i = 0; i < 128u; ++i) {
            const int8_t q = round_rn_i8_clamped(blk[i] * inv);
            qx[i] = q;
            qsum += int32_t(q);
        }

        const float step_b = peak / 127.0f;
        const float c_term = centre_shift * float(qsum);
        if (plain8) {
            for (int64_t r = 0; r < rows; ++r) {
                const uint8_t * wrow = p.streams.data() + size_t(r) * size_t(cols) + c0;
                int32_t acc = 0;
                for (size_t j = 0; j < 128u; ++j) acc += (int32_t(wrow[j]) - 128) * int32_t(qx[j]);
                y[size_t(r)] += float(acc) * step_b;
            }
        } else {
            const size_t kt0 = b * 8u;
            const int32_t q_bias = xor_sign ? 128 : 0;
            for (size_t rt = 0; rt < nt; ++rt) {
                std::array<int32_t, 16> dot{};
                for (size_t kt = 0; kt < 8u; ++kt) {
                    const size_t idx = ((kt0 + kt) * nt + rt) * p.tile_bytes;
                    decode_steps_v2(p.hdr.code, p.streams.subspan(idx, p.tile_bytes), 256, tile);
                    const int8_t * qptr = qx.data() + kt * 16u;
                    for (size_t i = 0; i < 16u; ++i) {
                        int32_t acc = 0;
                        const uint8_t * trow = tile.data() + i * 16u;
                        for (size_t j = 0; j < 16u; ++j) acc += (int32_t(trow[j]) - q_bias) * int32_t(qptr[j]);
                        dot[i] += acc;
                    }
                }
                const size_t r0 = rt * 16u;
                for (size_t i = 0; i < 16u; ++i) {
                    y[r0 + i] += (float(dot[i]) - c_term) * step_b;
                }
            }
        }
    }

    // Epilogue: unit * s_row * gain_out, then FWHT-128 + out_signs when rot_out == 128.
    const float gain_out = rot_out > 1 ? gain_128 : 1.0f;
    for (int64_t r = 0; r < rows; ++r) y[size_t(r)] *= p.hdr.unit * p.row_scales[size_t(r)] * gain_out;
    if (rot_out > 1) {
        for (size_t r0 = 0; r0 < size_t(rows); r0 += 128u) {
            fwht128_f32(y + r0);
            for (size_t i = 0; i < 128u; ++i) {
                if (p.out_signs[r0 + i]) y[r0 + i] = -y[r0 + i];
            }
        }
    }
}

std::vector<char> slice_plain8_rows(std::span<const char> raw, std::span<const uint32_t> ids) {
    if (ids.empty()) throw std::runtime_error("FITQ draft head: empty row list");
    FitqMat hdr{};
    if (raw.size() < sizeof hdr) throw std::runtime_error("FITQ draft head: truncated header");
    std::memcpy(&hdr, raw.data(), sizeof hdr);
    if (hdr.magic != FitqMat{}.magic || hdr.code != kFitqCodePlain8 || hdr.cols == 0 || hdr.rot_out_log2 != 0 ||
        hdr.out_sign_bytes != 0 || hdr.slot_bytes != 0) {
        throw std::runtime_error("FITQ draft vocabulary sub-head requires unrotated-output plain8 output.weight");
    }
    const uint64_t expected_scales = uint64_t(hdr.rows) * 2;
    const uint64_t expected_streams = uint64_t(hdr.rows) * hdr.cols;
    const uint64_t in_scales = sizeof hdr + uint64_t(hdr.sign_bytes);
    const uint64_t in_streams = fitq_stream_offset(hdr, false);
    if (hdr.row_scale_bytes != expected_scales || hdr.stream_bytes != expected_streams ||
        in_streams + hdr.stream_bytes != raw.size()) {
        throw std::runtime_error("FITQ draft head: payload length mismatch");
    }
    for (uint32_t id : ids) {
        if (id >= hdr.rows) throw std::runtime_error("FITQ draft head: vocabulary id out of range");
    }
    const uint64_t out_scale_bytes = uint64_t(ids.size()) * 2;
    const uint64_t out_stream_bytes = uint64_t(ids.size()) * hdr.cols;
    if (std::max(out_scale_bytes, out_stream_bytes) > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("FITQ draft head: sliced payload exceeds header limits");
    }
    FitqMat sub_hdr = hdr;
    sub_hdr.rows = uint32_t(ids.size());
    sub_hdr.row_scale_bytes = uint32_t(out_scale_bytes);
    sub_hdr.stream_bytes = uint32_t(out_stream_bytes);
    const uint64_t out_streams = fitq_stream_offset(sub_hdr, false);
    std::vector<char> sub(size_t(out_streams + out_stream_bytes));
    std::memcpy(sub.data(), &sub_hdr, sizeof sub_hdr);
    if (hdr.sign_bytes) std::memcpy(sub.data() + sizeof sub_hdr, raw.data() + sizeof hdr, hdr.sign_bytes);
    for (size_t i = 0; i < ids.size(); ++i) {
        const size_t row = size_t(ids[i]);
        std::memcpy(sub.data() + size_t(in_scales) + i * 2, raw.data() + size_t(in_scales) + row * 2, 2);
        std::memcpy(sub.data() + size_t(out_streams) + i * hdr.cols, raw.data() + size_t(in_streams) + row * hdr.cols, hdr.cols);
    }
    return sub;
}

namespace detail {

size_t sign_bytes(size_t count) {
    return (count / 32 + (count % 32 != 0)) * 4;
}

bool zero_sign_padding(Bytes bits, size_t count) {
    return count % 32 == 0 || (load_le<uint32_t>(bits.data() + bits.size() - 4) >> (count % 32)) == 0;
}

bool valid_row_scale(uint16_t half) {
    return (half & 0x7fff) != 0 && (half & 0x7c00) != 0x7c00;
}

bool zero_ring_padding(const CodeType & code, Bytes stream, size_t values) {
    const size_t bits = values / 4 * (code.step_bits - 4 * code.fine_bits);
    const size_t used = bits % 32;
    if (used == 0) return true;
    const auto word = load_le<uint32_t>(stream.data() + 4 * (bits / 32));
    return (word & (UINT32_MAX >> used)) == 0;
}

} // namespace detail
} // namespace tqllm::fitq
