#include "fitq_v2.hpp"

#include "gguf.hpp"

#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace tqllm::fitq {
namespace {

namespace fs = std::filesystem;

[[noreturn]] void fail(std::string_view where, std::string_view why) {
    throw std::runtime_error("fitq2: " + std::string(where) + ": " + std::string(why));
}

[[noreturn]] void fail_field(std::string_view where, const char * field, std::string_view why) {
    throw std::runtime_error("fitq2: " + std::string(where) + "." + field + ": " + std::string(why));
}

std::string slurp_manifest(const fs::path & p) {
    std::error_code ec;
    if (!fs::is_regular_file(p, ec) || ec) fail(p.string(), "not a regular file");
    const uint64_t sz = fs::file_size(p, ec);
    constexpr uint64_t kMaxManifestBytes = 256ull << 20;
    if (ec || sz == 0 || sz > kMaxManifestBytes) fail(p.string(), "invalid manifest file size");
    std::ifstream in(p, std::ios::binary);
    if (!in) fail(p.string(), "cannot open file");
    std::string buf(size_t(sz), '\0');
    in.read(buf.data(), std::streamsize(sz));
    if (!in) fail(p.string(), "truncated read");
    return buf;
}

bool is_v2_code(uint8_t code) {
    return code == 3 || code == 5 || code == kFitqCodeFq6;
}

uint8_t parse_v2_code(std::string_view s, std::string_view where) {
    if (s == "fq3p5") return 3;
    if (s == "fq5") return 5;
    if (s == "fq6") return kFitqCodeFq6;
    fail(where, "unsupported FITQ 2.0 code '" + std::string(s) + "'");
}

double parse_double_ascii(std::string_view tok, std::string_view where) {
    double val = 0.0;
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
    const auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), val);
    if (ec == std::errc::result_out_of_range) {
        if (val == 0.0) return 0.0;  // positive/negative subnormal underflow to zero
        fail(where, "number out of double range");
    }
    if (ec != std::errc{} || ptr != tok.data() + tok.size() || !std::isfinite(val))
        fail(where, "invalid floating-point number");
    return val;
#else
    std::istringstream iss{std::string(tok)};
    iss.imbue(std::locale::classic());
    iss >> val;
    if (!iss || !iss.eof() || !std::isfinite(val)) fail(where, "invalid floating-point number");
    return val;
#endif
}

// Fast single-pass streaming JSON scanner specialized for fitq_manifest.json.
// Avoids materializing a full DOM for the ~25 MB manifest (meta + 59K records).
class StreamJson {
public:
    explicit StreamJson(std::string_view src) : s_(src) {}

    void ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) ++i_;
    }
    bool eof() {
        ws();
        return i_ >= s_.size();
    }
    char peek() {
        ws();
        if (i_ >= s_.size()) fail("manifest", "unexpected end of JSON");
        return s_[i_];
    }
    void expect(char c) {
        if (peek() != c) fail("manifest", std::string("expected '") + c + "'");
        ++i_;
    }

    template <class Fn>
    void for_list(char open, char close, std::string_view where, Fn && elem) {
        expect(open);
        if (peek() != close) {
            for (;;) {
                elem();
                const char sep = peek();
                if (sep == ',') { ++i_; continue; }
                if (sep == close) break;
                fail(where, std::string("expected ',' or '") + close + "'");
            }
        }
        expect(close);
    }

    template <class Fn>
    void for_object(std::string_view where, Fn && on_member) {
        for_list('{', '}', where, [&] {
            std::string key = read_string();
            expect(':');
            on_member(std::move(key));
        });
    }

    // Read a string into a reusable scratch buffer, returning a view valid until the next read_string_into().
    std::string_view read_string_into(std::string & scratch) {
        expect('"');
        const size_t start = i_;
        while (i_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[i_]);
            if (c == '"') {
                const std::string_view view(s_.data() + start, i_ - start);
                ++i_;
                return view;
            }
            if (c == '\\' || c < 0x20) break;
            ++i_;
        }
        scratch.assign(s_.data() + start, i_ - start);
        read_string_escaped_tail(&scratch);
        return scratch;
    }

    std::string read_string() {
        expect('"');
        const size_t start = i_;
        while (i_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[i_]);
            if (c == '"') {
                std::string out(s_.data() + start, i_ - start);
                ++i_;
                return out;
            }
            if (c == '\\' || c < 0x20) break;
            ++i_;
        }
        std::string out(s_.data() + start, i_ - start);
        read_string_escaped_tail(&out);
        return out;
    }

    bool try_read_null() {
        if (peek() != 'n') return false;
        if (s_.substr(i_, 4) != "null") fail("manifest", "invalid token");
        i_ += 4;
        return true;
    }

    // Syntax-only RFC 8259 number scanner (zero heap allocation, zero float conversion).
    std::string_view scan_number() {
        ws();
        const size_t start = i_;
        if (i_ < s_.size() && s_[i_] == '-') ++i_;
        if (i_ >= s_.size()) fail("manifest", "invalid number");
        if (s_[i_] == '0') {
            ++i_;
        } else if (s_[i_] >= '1' && s_[i_] <= '9') {
            while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
        } else {
            fail("manifest", "invalid number");
        }
        if (i_ < s_.size() && s_[i_] == '.') {
            ++i_;
            if (i_ >= s_.size() || s_[i_] < '0' || s_[i_] > '9') fail("manifest", "invalid number fraction");
            while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
        }
        if (i_ < s_.size() && (s_[i_] == 'e' || s_[i_] == 'E')) {
            ++i_;
            if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-')) ++i_;
            if (i_ >= s_.size() || s_[i_] < '0' || s_[i_] > '9') fail("manifest", "invalid number exponent");
            while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
        }
        return s_.substr(start, i_ - start);
    }

    double read_number(std::string_view where) {
        return parse_double_ascii(scan_number(), where);
    }

    uint64_t read_u64(std::string_view where, const char * field) {
        const std::string_view tok = scan_number();
        uint64_t val = 0;
        const auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), val);
        if (ec != std::errc{} || ptr != tok.data() + tok.size())
            fail_field(where, field, "expected non-negative integer");
        return val;
    }

    void skip_string() {
        expect('"');
        while (i_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[i_]);
            if (c == '"') { ++i_; return; }
            if (c == '\\') {
                read_string_escaped_tail(nullptr);
                return;
            }
            if (c < 0x20) fail("manifest", "control character in string");
            ++i_;
        }
        fail("manifest", "unterminated string");
    }

    void skip_value(int depth = 0) {
        if (depth > 64) fail("manifest", "JSON nesting too deep");
        const char c = peek();
        if (c == '"') { skip_string(); return; }
        if (c == '{') {
            for_list('{', '}', "manifest", [&] {
                skip_string();
                expect(':');
                skip_value(depth + 1);
            });
            return;
        }
        if (c == '[') {
            for_list('[', ']', "manifest", [&] { skip_value(depth + 1); });
            return;
        }
        if (c == 't' && s_.substr(i_, 4) == "true") { i_ += 4; return; }
        if (c == 'f' && s_.substr(i_, 5) == "false") { i_ += 5; return; }
        if (c == 'n' && s_.substr(i_, 4) == "null") { i_ += 4; return; }
        if (c == '-' || (c >= '0' && c <= '9')) { (void) scan_number(); return; }
        fail("manifest", "unexpected JSON token");
    }

private:
    void read_string_escaped_tail(std::string * out) {
        while (i_ < s_.size() && s_[i_] != '"') {
            if (s_[i_] == '\\') {
                if (++i_ >= s_.size()) fail("manifest", "truncated string escape");
                const char e = s_[i_++];
                switch (e) {
                    case '"':  if (out) out->push_back('"'); break;
                    case '\\': if (out) out->push_back('\\'); break;
                    case '/':  if (out) out->push_back('/'); break;
                    case 'b':  if (out) out->push_back('\b'); break;
                    case 'f':  if (out) out->push_back('\f'); break;
                    case 'n':  if (out) out->push_back('\n'); break;
                    case 'r':  if (out) out->push_back('\r'); break;
                    case 't':  if (out) out->push_back('\t'); break;
                    case 'u': {
                        const uint16_t first = read_hex4();
                        uint32_t cp = first;
                        if (first >= 0xD800 && first <= 0xDBFF) {
                            if (i_ + 2 > s_.size() || s_[i_] != '\\' || s_[i_ + 1] != 'u')
                                fail("manifest", "missing low surrogate");
                            i_ += 2;
                            const uint16_t second = read_hex4();
                            if (second < 0xDC00 || second > 0xDFFF) fail("manifest", "invalid low surrogate");
                            cp = 0x10000u + ((uint32_t(first) - 0xD800u) << 10) + (uint32_t(second) - 0xDC00u);
                        } else if (first >= 0xDC00 && first <= 0xDFFF) {
                            fail("manifest", "unexpected low surrogate");
                        }
                        if (out) append_utf8(*out, cp);
                        break;
                    }
                    default: fail("manifest", "invalid string escape");
                }
            } else {
                if (static_cast<unsigned char>(s_[i_]) < 0x20) fail("manifest", "control character in string");
                if (out) out->push_back(s_[i_]);
                ++i_;
            }
        }
        expect('"');
    }

    uint16_t read_hex4() {
        if (i_ + 4 > s_.size()) fail("manifest", "short unicode escape");
        uint16_t v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s_[i_++];
            v = uint16_t(v << 4);
            if (c >= '0' && c <= '9') v = uint16_t(v + (c - '0'));
            else if (c >= 'a' && c <= 'f') v = uint16_t(v + (c - 'a' + 10));
            else if (c >= 'A' && c <= 'F') v = uint16_t(v + (c - 'A' + 10));
            else fail("manifest", "invalid unicode escape");
        }
        return v;
    }

    static void append_utf8(std::string & out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(char(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(char(0xC0u | (cp >> 6)));
            out.push_back(char(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(char(0xE0u | (cp >> 12)));
            out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(char(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(char(0xF0u | (cp >> 18)));
            out.push_back(char(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(char(0x80u | (cp & 0x3Fu)));
        }
    }

    std::string_view s_;
    size_t i_ = 0;
};

void parse_tensor_record(StreamJson & js, std::string && name, V2Manifest & out,
                         std::unordered_set<std::string> & seen_exact) {
    enum FieldBit : uint32_t {
        kKind = 1u << 0, kCode = 1u << 1, kSignIn = 1u << 2, kTileOrder = 1u << 3,
        kRotIn = 1u << 4, kRotOut = 1u << 5, kN = 1u << 6, kBlock = 1u << 7,
        kUnit = 1u << 8, kShape = 1u << 9, kParts = 1u << 10,
    };
    uint32_t seen = 0;
    auto mark = [&](uint32_t bit, const char * field) {
        if (seen & bit) fail_field(name, field, "duplicate key");
        seen |= bit;
    };

    std::string kind, code_str, sign_in, tile_order;
    std::string part_streams, part_s_row, part_out_signs, part_bits;
    std::string key_buf, val_buf;
    uint64_t shape[2] = {};
    size_t shape_len = 0;
    uint64_t rot_in = 0, rot_out = 0, n_val = 0, block_val = 0;
    double unit_val = 0.0;

    js.for_list('{', '}', name, [&] {
        const std::string_view key = js.read_string_into(key_buf);
        js.expect(':');
        if (key == "kind") {
            mark(kKind, "kind");
            kind = js.read_string();
        } else if (key == "code") {
            mark(kCode, "code");
            if (!js.try_read_null()) code_str = js.read_string();
        } else if (key == "sign_in") {
            mark(kSignIn, "sign_in");
            if (!js.try_read_null()) sign_in = js.read_string();
        } else if (key == "tile_order") {
            mark(kTileOrder, "tile_order");
            if (!js.try_read_null()) tile_order = js.read_string();
        } else if (key == "rot_in") {
            mark(kRotIn, "rot_in");
            if (!js.try_read_null()) rot_in = js.read_u64(name, "rot_in");
        } else if (key == "rot_out") {
            mark(kRotOut, "rot_out");
            if (!js.try_read_null()) rot_out = js.read_u64(name, "rot_out");
        } else if (key == "n") {
            mark(kN, "n");
            n_val = js.read_u64(name, "n");
        } else if (key == "block") {
            mark(kBlock, "block");
            block_val = js.read_u64(name, "block");
        } else if (key == "unit") {
            mark(kUnit, "unit");
            if (!js.try_read_null()) unit_val = js.read_number(name);
        } else if (key == "shape") {
            mark(kShape, "shape");
            js.for_list('[', ']', name, [&] {
                const uint64_t d = js.read_u64(name, "shape");
                if (shape_len < 2) shape[shape_len] = d;
                ++shape_len;
            });
        } else if (key == "parts") {
            mark(kParts, "parts");
            uint32_t p_seen = 0;
            auto pmark = [&](uint32_t bit, const char * pf) {
                if (p_seen & bit) fail_field(name, pf, "duplicate part key");
                p_seen |= bit;
            };
            js.for_list('{', '}', name, [&] {
                const std::string_view pk = js.read_string_into(val_buf);
                js.expect(':');
                if (pk == "streams") {
                    pmark(1u << 0, "parts.streams");
                    if (!js.try_read_null()) part_streams = js.read_string();
                } else if (pk == "s_row") {
                    pmark(1u << 1, "parts.s_row");
                    if (!js.try_read_null()) part_s_row = js.read_string();
                } else if (pk == "out_signs") {
                    pmark(1u << 2, "parts.out_signs");
                    if (!js.try_read_null()) part_out_signs = js.read_string();
                } else if (pk == "bits") {
                    pmark(1u << 3, "parts.bits");
                    if (!js.try_read_null()) part_bits = js.read_string();
                } else {
                    js.skip_value();
                }
            });
        } else {
            js.skip_value();
        }
    });

    if (out.packed.contains(name) || out.signs.contains(name) || seen_exact.contains(name))
        fail(name, "duplicate tensor record");

    if (kind == "exact") {
        seen_exact.insert(std::move(name));
        return;
    }
    if (kind == "signs") {
        const uint64_t n = (seen & kN) ? n_val : (shape_len == 1 ? shape[0] : 0);
        if (n == 0 || (n % 128u) != 0 || n > std::numeric_limits<uint32_t>::max())
            fail(name, "invalid signs length");
        if (shape_len != 0 && (shape_len != 1 || shape[0] != n))
            fail(name, "signs shape does not match n");
        if (block_val != 128u) fail(name, "signs block must be 128");
        if (part_bits.empty()) fail(name, "missing signs bits part");
        V2Sign s;
        s.n = uint32_t(n);
        s.part_bits = std::move(part_bits);
        out.signs.emplace(std::move(name), std::move(s));
        return;
    }
    if (kind == "packed") {
        if (!tile_order.empty() && tile_order != "input_major")
            fail(name, "unsupported tile_order '" + tile_order + "'");
        if (shape_len != 2 || shape[0] == 0 || shape[1] == 0 ||
            (shape[0] % 128u) != 0 || (shape[1] % 128u) != 0 ||
            shape[0] > std::numeric_limits<uint32_t>::max() ||
            shape[1] > std::numeric_limits<uint32_t>::max())
            fail(name, "packed shape must be 2-D multiples of 128");
        if (rot_in != 128u) fail(name, "packed rot_in must be 128");
        if (rot_out != 1u && rot_out != 128u) fail(name, "packed rot_out must be 1 or 128");
        const float unit_f = float(unit_val);
        if (!std::isfinite(unit_val) || !std::isfinite(unit_f) || unit_f <= 0.0f)
            fail(name, "invalid unit");
        if (sign_in.empty()) fail(name, "missing sign_in");
        if (part_streams.empty() || part_s_row.empty()) fail(name, "missing streams or s_row part");
        if (rot_out > 1u && part_out_signs.empty()) fail(name, "missing out_signs part");
        if (rot_out == 1u && !part_out_signs.empty()) fail(name, "unexpected out_signs with rot_out=1");
        V2Packed p;
        p.code = parse_v2_code(code_str, name);
        p.rot_in_log2 = 7;
        p.rot_out_log2 = rot_out == 128u ? 7 : 0;
        p.rows = uint32_t(shape[0]);
        p.cols = uint32_t(shape[1]);
        p.unit = unit_f;
        p.sign_in = std::move(sign_in);
        p.part_streams = std::move(part_streams);
        p.part_s_row = std::move(part_s_row);
        p.part_out_signs = std::move(part_out_signs);
        out.packed.emplace(std::move(name), std::move(p));
        return;
    }
    fail(name, "unsupported record kind '" + kind + "'");
}

uint32_t checked_u32(uint64_t n, std::string_view where, const char * field) {
    if (n > std::numeric_limits<uint32_t>::max()) fail_field(where, field, "exceeds 32-bit FitqMat header field");
    return uint32_t(n);
}

const SafeTensor & need_st(const std::map<std::string, SafeTensor> & st_index, const std::string & key,
                           std::string_view where) {
    const auto it = st_index.find(key);
    if (it == st_index.end()) fail(where, "missing safetensors part '" + key + "'");
    return it->second;
}

uint64_t map_block_index(const std::vector<uint32_t> & order, uint64_t block, uint64_t offset, uint64_t i) {
    if (order.empty() || i < offset) return i;
    const uint64_t j = (i - offset) / block;
    const uint64_t r = (i - offset) % block;
    return j < order.size() ? (offset + uint64_t(order[size_t(j)]) * block + r) : i;
}

void validate_order(const std::vector<uint32_t> & order, uint64_t block, uint64_t offset, uint64_t extent,
                    const char * axis) {
    if (order.empty()) return;
    if (block == 0 || (block % 128u) != 0 || (offset % 128u) != 0)
        fail(axis, "FITQ 2.0 block order must align to 128");
    if (offset > extent || order.size() > (extent - offset) / block)
        fail(axis, "FITQ 2.0 block order exceeds tensor extent");
    const uint64_t nblk = (extent - offset) / block;
    for (uint32_t idx : order) {
        if (uint64_t(idx) >= nblk) fail(axis, "FITQ 2.0 block order index out of range");
    }
}

}  // namespace

const V2Packed * V2Manifest::find_packed(const std::string & name) const {
    const auto it = packed.find(name);
    return it == packed.end() ? nullptr : &it->second;
}

const V2Sign * V2Manifest::find_sign(const std::string & name) const {
    const auto it = signs.find(name);
    return it == signs.end() ? nullptr : &it->second;
}

bool is_fitq2_folder(const fs::path & dir) {
    std::error_code ec;
    return fs::is_directory(dir, ec) && !ec && fs::is_regular_file(dir / "fitq_manifest.json", ec) && !ec;
}

V2Manifest parse_fitq2_manifest(const fs::path & dir) {
    const std::string text = slurp_manifest(dir / "fitq_manifest.json");
    StreamJson js(text);
    V2Manifest out;
    out.packed.reserve(text.size() / 400u + 64u);
    out.signs.reserve(text.size() / 1024u + 64u);
    std::unordered_set<std::string> seen_exact;

    std::string format, tile_order;
    uint64_t version = 0;
    uint32_t root_seen = 0;
    auto mark_root = [&](uint32_t bit, const char * field) {
        if (root_seen & bit) fail(field, "duplicate top-level key");
        root_seen |= bit;
    };

    js.for_object("manifest", [&](std::string && key) {
        if (key == "format") {
            mark_root(1u << 0, "format");
            format = js.read_string();
        } else if (key == "version") {
            mark_root(1u << 1, "version");
            version = js.read_u64("manifest", "version");
        } else if (key == "tile_order") {
            mark_root(1u << 2, "tile_order");
            tile_order = js.read_string();
        } else if (key == "tensors") {
            mark_root(1u << 3, "tensors");
            js.for_object("tensors", [&](std::string && tname) {
                parse_tensor_record(js, std::move(tname), out, seen_exact);
            });
        } else {
            js.skip_value();
        }
    });
    if (!js.eof()) fail("manifest", "trailing data after JSON root");
    if (format != "FITQ") fail("format", "expected 'FITQ'");
    if (version != 2u) fail("version", "expected 2");
    if (tile_order != "input_major") fail("tile_order", "expected 'input_major'");
    if (out.packed.empty()) fail("tensors", "missing packed tensors");

    for (const auto & [name, rec] : out.packed) {
        const V2Sign * s = out.find_sign(rec.sign_in);
        if (!s) fail(name, "missing sign_in record '" + rec.sign_in + "'");
        if (s->n != rec.cols) fail(name, "sign_in length does not match cols");
    }
    return out;
}

uint32_t fitq2_dense_gguf_type(uint8_t code) {
    switch (code) {
        case 3: return GGML_FITQ2_FQ3P5;
        case 5: return GGML_FITQ2_FQ5;
        case kFitqCodeFq6: return GGML_FITQ2_FQ6;
        default: fail("code", "unsupported FITQ 2.0 dense code " + std::to_string(code));
    }
}

uint32_t fitq2_slot_bytes(const FitqMat & hdr) {
    const uint64_t end = fitq_stream_offset(hdr, true) + uint64_t(hdr.stream_bytes);
    const uint64_t aligned = (end + 63u) & ~uint64_t(63u);
    return checked_u32(aligned, "fitq2", "slot_bytes");
}

V2MatParts resolve_fitq2_parts(const V2Manifest & manifest,
                               const std::string & name,
                               const V2Packed & rec,
                               const std::map<std::string, SafeTensor> & st_index) {
    if (!is_v2_code(rec.code)) fail(name, "invalid FITQ 2.0 code");
    if (rec.rows == 0 || (rec.rows % 128u) != 0 || rec.cols == 0 || (rec.cols % 128u) != 0)
        fail(name, "rows/cols must be positive multiples of 128");
    if (rec.rot_in_log2 != 7 || (rec.rot_out_log2 != 0 && rec.rot_out_log2 != 7))
        fail(name, "invalid FITQ 2.0 rotation block");
    if (!std::isfinite(rec.unit) || rec.unit <= 0.0f) fail(name, "invalid unit");

    const V2Sign * sign = manifest.find_sign(rec.sign_in);
    if (!sign || sign->n != rec.cols) fail(name, "invalid sign_in reference");
    const SafeTensor & in_s = need_st(st_index, sign->part_bits, name);
    const SafeTensor & sr = need_st(st_index, rec.part_s_row, name);
    const SafeTensor & st = need_st(st_index, rec.part_streams, name);
    SafeTensor out_s{};
    const bool has_out = rec.rot_out_log2 > 0;
    if (has_out) out_s = need_st(st_index, rec.part_out_signs, name);

    const uint64_t expect_in_bytes = uint64_t(rec.cols) / 8u;
    const uint64_t expect_sr_bytes = uint64_t(rec.rows) * 4u;
    const uint64_t expect_out_bytes = has_out ? uint64_t(rec.rows) / 8u : 0u;
    const uint32_t tile_b = fitq_tile_bytes(rec.code);
    const uint64_t kt = uint64_t(rec.cols) / 16u;
    const uint64_t nt = uint64_t(rec.rows) / 16u;
    const uint64_t tw = uint64_t(tile_b) / 4u;
    const uint64_t expect_st_bytes = kt * nt * uint64_t(tile_b);

    if (in_s.dtype != "U32" || in_s.bytes != expect_in_bytes)
        fail(name, "in_signs dtype/size mismatch");
    if (sr.dtype != "F32" || sr.bytes != expect_sr_bytes)
        fail(name, "s_row dtype/size mismatch (expected F32)");
    if (has_out && (out_s.dtype != "U32" || out_s.bytes != expect_out_bytes))
        fail(name, "out_signs dtype/size mismatch");
    if (st.dtype != "U32" || st.bytes != expect_st_bytes ||
        st.shape.size() != 3 || st.shape[0] != kt || st.shape[1] != nt || st.shape[2] != tw)
        fail(name, "streams dtype/shape/size mismatch (expected U32 [cols/16, rows/16, W])");

    FitqMat hdr{};
    hdr.code = rec.code;
    hdr.rot_in_log2 = rec.rot_in_log2;
    hdr.rot_out_log2 = rec.rot_out_log2;
    hdr.flags = uint8_t(kFitqV2Flags | kFitqFlagInSign | (has_out ? kFitqFlagOutSign : 0u));
    hdr.rows = rec.rows;
    hdr.cols = rec.cols;
    hdr.sign_bytes = checked_u32(in_s.bytes, name, "in_signs");
    hdr.row_scale_bytes = checked_u32(sr.bytes, name, "s_row");
    hdr.out_sign_bytes = checked_u32(out_s.bytes, name, "out_signs");
    hdr.stream_bytes = checked_u32(st.bytes, name, "streams");
    hdr.slot_bytes = 0;
    hdr.unit = rec.unit;
    hdr.centre = fitq_code_centre(rec.code);

    V2MatParts parts;
    parts.hdr = hdr;
    parts.in_signs = in_s;
    parts.s_row = sr;
    parts.out_signs = out_s;
    parts.streams = st;
    parts.payload_bytes = fitq_stream_offset(hdr, false) + uint64_t(hdr.stream_bytes);
    return parts;
}

bool try_validate_fitq2_header(const char * data, size_t size,
                               int64_t expected_rows, int64_t expected_cols,
                               int expected_code, int require_expert,
                               FitqMat & hdr_out, const char ** err_out) noexcept {
    auto bad = [&](const char * msg) {
        if (err_out) *err_out = msg;
        return false;
    };
    if (!data || size < sizeof(FitqMat)) return bad("header size");
    FitqMat hdr{};
    std::memcpy(&hdr, data, sizeof hdr);
    if (hdr.magic != FitqMat{}.magic) return bad("magic");
    if (!is_v2_code(hdr.code)) return bad("code");
    if (expected_code >= 0 && hdr.code != uint8_t(expected_code)) return bad("type/code");
    if (hdr.rows == 0 || (hdr.rows % 128u) != 0) return bad("rows");
    if (expected_rows > 0 && hdr.rows != uint64_t(expected_rows)) return bad("rows");
    if (hdr.cols == 0 || (hdr.cols % 128u) != 0) return bad("cols");
    if (expected_cols > 0 && hdr.cols != uint64_t(expected_cols)) return bad("cols");
    if (hdr.rot_in_log2 != 7) return bad("rot_in_log2");
    if (hdr.rot_out_log2 != 0 && hdr.rot_out_log2 != 7) return bad("rot_out_log2");
    for (uint32_t r : hdr.reserved) if (r != 0) return bad("reserved");
    const bool has_out = hdr.rot_out_log2 != 0;
    const uint8_t want_flags = uint8_t(kFitqV2Flags | kFitqFlagInSign | (has_out ? kFitqFlagOutSign : 0u));
    if (hdr.flags != want_flags) return bad("flags");
    if (hdr.sign_bytes != hdr.cols / 8u) return bad("sign_bytes");
    if (hdr.row_scale_bytes != uint64_t(hdr.rows) * 4u) return bad("row_scale_bytes");
    if (hdr.out_sign_bytes != (has_out ? hdr.rows / 8u : 0u)) return bad("out_sign_bytes");
    const uint64_t tile_b = fitq_tile_bytes(hdr.code);
    const uint64_t tiles = (uint64_t(hdr.rows) / 16u) * (uint64_t(hdr.cols) / 16u);
    if (tile_b == 0 || hdr.stream_bytes != tiles * tile_b) return bad("stream_bytes");
    if (!std::isfinite(hdr.unit) || hdr.unit <= 0.0f) return bad("unit");
    if (!std::isfinite(hdr.centre) || hdr.centre != fitq_code_centre(hdr.code)) return bad("centre");
    if (require_expert == 0 && hdr.slot_bytes != 0) return bad("slot_bytes");
    if (require_expert == 1 && hdr.slot_bytes == 0) return bad("slot_bytes");
    const uint64_t st_off = fitq_stream_offset(hdr, false);
    if (hdr.slot_bytes != 0) {
        if ((hdr.slot_bytes % 64u) != 0 || hdr.slot_bytes != size ||
            st_off > size || hdr.stream_bytes > size - st_off) {
            return bad("slot_bytes");
        }
    } else {
        if (st_off > size || hdr.stream_bytes != size - st_off) return bad("payload length");
    }
    hdr_out = hdr;
    return true;
}

FitqMat validate_fitq2_header(std::span<const char> raw,
                              int64_t expected_rows, int64_t expected_cols,
                              int expected_code, int require_expert,
                              const char * prefix) {
    FitqMat hdr{};
    const char * err = nullptr;
    if (!try_validate_fitq2_header(raw.data(), raw.size(), expected_rows, expected_cols,
                                   expected_code, require_expert, hdr, &err)) {
        throw std::runtime_error(std::string(prefix) + ": invalid " + (err ? err : "header"));
    }
    return hdr;
}

std::vector<char> reorder_fitq2_payload(std::span<const char> raw,
                                        const std::vector<uint32_t> & row_order, uint64_t row_block, uint64_t row_offset,
                                        const std::vector<uint32_t> & col_order, uint64_t col_block, uint64_t col_offset) {
    const FitqMat hdr = validate_fitq2_header(raw, 0, 0, -1, -1, "fitq_v2: reorder");
    const uint32_t tile_b = fitq_tile_bytes(hdr.code);
    const uint64_t kt = uint64_t(hdr.cols) / 16u;
    const uint64_t nt = uint64_t(hdr.rows) / 16u;
    const uint64_t st_off = fitq_stream_offset(hdr, false);
    validate_order(row_order, row_block, row_offset, hdr.rows, "row_order");
    validate_order(col_order, col_block, col_offset, hdr.cols, "col_order");
    if (row_order.empty() && col_order.empty()) return std::vector<char>(raw.begin(), raw.end());

    const uint64_t in_off = sizeof(FitqMat);
    const uint64_t sr_off = in_off + hdr.sign_bytes;
    const uint64_t out_off = sr_off + hdr.row_scale_bytes;
    const uint64_t st_end = st_off + hdr.stream_bytes;

    // Copy metadata prefix and any trailing slot padding only (loop below writes 100% of streams).
    std::vector<char> out(raw.size());
    std::memcpy(out.data(), raw.data(), size_t(st_off));
    if (raw.size() > st_end) std::memcpy(out.data() + st_end, raw.data() + st_end, raw.size() - size_t(st_end));

    auto permute_blocks = [&](uint64_t sec_off, const std::vector<uint32_t> & order,
                              uint64_t block_b, uint64_t off_b) {
        for (size_t j = 0; j < order.size(); ++j) {
            std::memcpy(out.data() + sec_off + off_b + uint64_t(j) * block_b,
                        raw.data() + sec_off + off_b + uint64_t(order[j]) * block_b, size_t(block_b));
        }
    };
    if (!col_order.empty()) permute_blocks(in_off, col_order, col_block / 8u, col_offset / 8u);
    if (!row_order.empty()) {
        permute_blocks(sr_off, row_order, row_block * 4u, row_offset * 4u);
        if (hdr.out_sign_bytes > 0) permute_blocks(out_off, row_order, row_block / 8u, row_offset / 8u);
    }

    const char * src_st = raw.data() + st_off;
    char * dst_st = out.data() + st_off;
    for (uint64_t k = 0; k < kt; ++k) {
        const uint64_t ks = map_block_index(col_order, col_block, col_offset, k * 16u) / 16u;
        for (uint64_t n = 0; n < nt; ++n) {
            const uint64_t ns = map_block_index(row_order, row_block, row_offset, n * 16u) / 16u;
            std::memcpy(dst_st + (k * nt + n) * tile_b, src_st + (ks * nt + ns) * tile_b, tile_b);
        }
    }
    return out;
}

bool try_concat_fitq2_dense_payloads(std::span<const std::span<const char>> parts,
                                     std::vector<char> & out) {
    if (parts.size() < 2u) {
        out.clear();
        return false;
    }
    FitqMat base{};
    if (!try_validate_fitq2_header(parts[0].data(), parts[0].size(), 0, 0, -1, /*require_expert=*/0, base)) {
        out.clear();
        return false;
    }
    const uint32_t tile_b = fitq_tile_bytes(base.code);
    const char * base_in_signs = parts[0].data() + sizeof(FitqMat);

    struct PartInfo {
        FitqMat hdr;
        const char * stream = nullptr;
        uint64_t chunk_bytes = 0;
    };
    std::vector<PartInfo> info(parts.size());
    info[0] = {base, parts[0].data() + fitq_stream_offset(base, false), (uint64_t(base.rows) / 16u) * uint64_t(tile_b)};
    uint64_t total_rows = base.rows;
    for (size_t i = 1; i < parts.size(); ++i) {
        FitqMat h{};
        if (!try_validate_fitq2_header(parts[i].data(), parts[i].size(), 0, int64_t(base.cols),
                                       int(base.code), /*require_expert=*/0, h) ||
            h.rot_out_log2 != base.rot_out_log2 || h.unit != base.unit ||
            std::memcmp(parts[i].data() + sizeof(FitqMat), base_in_signs, base.sign_bytes) != 0 ||
            total_rows > uint64_t(std::numeric_limits<uint32_t>::max()) - uint64_t(h.rows)) {
            out.clear();
            return false;
        }
        total_rows += h.rows;
        info[i] = {h, parts[i].data() + fitq_stream_offset(h, false), (uint64_t(h.rows) / 16u) * uint64_t(tile_b)};
    }

    const bool has_out = base.rot_out_log2 != 0;
    const uint64_t row_scale_b = total_rows * 4u;
    const uint64_t out_sign_b = has_out ? (total_rows / 8u) : 0u;
    const uint64_t kt = uint64_t(base.cols) / 16u;
    const uint64_t total_nt = total_rows / 16u;
    if (row_scale_b > std::numeric_limits<uint32_t>::max() ||
        out_sign_b > std::numeric_limits<uint32_t>::max() ||
        kt > (uint64_t(std::numeric_limits<uint32_t>::max()) / uint64_t(tile_b)) / total_nt) {
        out.clear();
        return false;
    }
    const uint64_t stream_b = kt * total_nt * uint64_t(tile_b);

    FitqMat merged = base;
    merged.rows = uint32_t(total_rows);
    merged.row_scale_bytes = uint32_t(row_scale_b);
    merged.out_sign_bytes = uint32_t(out_sign_b);
    merged.stream_bytes = uint32_t(stream_b);
    merged.slot_bytes = 0;

    const uint64_t st_off = fitq_stream_offset(merged, false);
    if (st_off > std::numeric_limits<size_t>::max() - stream_b) {
        out.clear();
        return false;
    }
    // Build into a fresh buffer so callers may safely pass spans aliasing `out`.
    std::vector<char> tmp(size_t(st_off + stream_b));
    std::memcpy(tmp.data(), &merged, sizeof(merged));
    std::memcpy(tmp.data() + sizeof(FitqMat), base_in_signs, merged.sign_bytes);

    const uint64_t sr_dst_base = sizeof(FitqMat) + uint64_t(merged.sign_bytes);
    const uint64_t out_dst_base = sr_dst_base + row_scale_b;
    uint64_t sr_pos = 0, os_pos = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        const auto & h = info[i].hdr;
        const char * src = parts[i].data();
        const uint64_t sr_src = sizeof(FitqMat) + uint64_t(h.sign_bytes);
        std::memcpy(tmp.data() + sr_dst_base + sr_pos, src + sr_src, h.row_scale_bytes);
        sr_pos += h.row_scale_bytes;
        if (has_out) {
            std::memcpy(tmp.data() + out_dst_base + os_pos, src + sr_src + h.row_scale_bytes, h.out_sign_bytes);
            os_pos += h.out_sign_bytes;
        }
    }

    char * dst = tmp.data() + st_off;
    for (uint64_t k = 0; k < kt; ++k) {
        for (size_t i = 0; i < parts.size(); ++i) {
            const uint64_t cb = info[i].chunk_bytes;
            std::memcpy(dst, info[i].stream + k * cb, size_t(cb));
            dst += cb;
        }
    }
    out = std::move(tmp);
    return true;
}

}  // namespace tqllm::fitq
