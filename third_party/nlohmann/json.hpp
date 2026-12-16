#pragma once
// Minimal JSON reader for checkpoint metadata (safetensors headers, index and config files).
#include <cstdint>
#include <cctype>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tqllm {

// Just enough JSON for safetensors headers and index files: objects, arrays, strings, integers, literals.
struct Json {
    enum Kind { Null, Bool, Number, String, Array, Object, Raw } kind = Null;  // Raw is writer-only, validated text.
    std::string str;  // string or raw data, or an exact numeric literal retained for prompt rendering
    double num = 0;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;
    size_t src_begin = 0, src_end = 0;  // span in the parser's source, excluding surrounding whitespace

    const Json * get(const std::string & k) const {
        for (const auto & [key, v] : obj)
            if (key == k) return &v;
        return nullptr;
    }
    Json * get(const std::string & k) { return const_cast<Json *>(std::as_const(*this).get(k)); }
};

class Parser {
public:
    enum class Numbers { Decode, Defer };
    explicit Parser(const std::string & s, Numbers numbers = Numbers::Decode) : s_(s), numbers_(numbers) {}
    Json parse() {
        Json v = value();
        ws();
        if (i_ != s_.size()) fail("trailing data");
        return v;
    }
    // Decode deferred numbers in a tree from this parser. Replaced subtrees need not be decoded.
    void read_numbers(Json & v) const {
        if (v.kind == Json::Number) read_number(v);
        for (auto & item : v.arr) read_numbers(item);
        for (auto & entry : v.obj) read_numbers(entry.second);
    }

private:
    const std::string & s_;
    const Numbers numbers_;
    size_t i_ = 0;
    int depth_ = 0;  // arrays / objects open; request bodies are untrusted, so recursion is bounded
    static constexpr int kMaxDepth = 512;
    struct Nest {
        Parser & p;
        explicit Nest(Parser & q) : p(q) { if (++p.depth_ > kMaxDepth) p.fail("nesting deeper than 512 levels"); }
        ~Nest() { --p.depth_; }
    };

    [[noreturn]] void fail(const char * what) { throw std::runtime_error(std::string("safetensors JSON: ") + what); }
    void ws() {
        while (i_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[i_]))) ++i_;
    }
    char peek() {
        ws();
        if (i_ >= s_.size()) fail("unexpected end");
        return s_[i_];
    }
    void expect(char c) {
        if (peek() != c) fail("unexpected character");
        ++i_;
    }
    uint16_t hex4() {
        if (i_ + 4 > s_.size()) fail("short unicode escape");
        uint16_t value = 0;
        for (int n = 0; n < 4; ++n) {
            const char c = s_[i_++];
            value = static_cast<uint16_t>(value << 4);
            if (c >= '0' && c <= '9') value = static_cast<uint16_t>(value + c - '0');
            else if (c >= 'a' && c <= 'f') value = static_cast<uint16_t>(value + c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') value = static_cast<uint16_t>(value + c - 'A' + 10);
            else fail("invalid unicode escape");
        }
        return value;
    }
    void utf8(std::string & out, uint32_t cp) {
        if (cp <= 0x7F) out.push_back(static_cast<char>(cp));
        else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0x10FFFF) {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else fail("invalid unicode code point");
    }
    std::string string() {
        expect('"');
        std::string out;
        while (i_ < s_.size() && s_[i_] != '"') {
            if (s_[i_] == '\\') {
                if (++i_ >= s_.size()) fail("bad escape");
                const char e = s_[i_];
                switch (e) {
                    case '"': out.push_back('"'); ++i_; break;
                    case '\\': out.push_back('\\'); ++i_; break;
                    case '/': out.push_back('/'); ++i_; break;
                    case 'b': out.push_back('\b'); ++i_; break;
                    case 'f': out.push_back('\f'); ++i_; break;
                    case 'n': out.push_back('\n'); ++i_; break;
                    case 'r': out.push_back('\r'); ++i_; break;
                    case 't': out.push_back('\t'); ++i_; break;
                    case 'u': {
                        ++i_;
                        const uint16_t first = hex4();
                        uint32_t cp = first;
                        if (first >= 0xD800 && first <= 0xDBFF) {
                            if (i_ + 2 > s_.size() || s_[i_] != '\\' || s_[i_ + 1] != 'u') fail("missing low surrogate");
                            i_ += 2;
                            const uint16_t second = hex4();
                            if (second < 0xDC00 || second > 0xDFFF) fail("invalid low surrogate");
                            cp = 0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00);
                        } else if (first >= 0xDC00 && first <= 0xDFFF) fail("unexpected low surrogate");
                        utf8(out, cp);
                        break;
                    }
                    default: fail("invalid escape");
                }
            } else {
                if (static_cast<unsigned char>(s_[i_]) < 0x20) fail("control character in string");
                out += s_[i_];
                ++i_;
            }
        }
        expect('"');
        return out;
    }
    void read_number(Json & v) const { v.num = std::stod(s_.substr(v.src_begin, v.src_end - v.src_begin)); }
    Json value() {
        const char c = peek();
        const size_t begin = i_;
        Json v = value(c);
        v.src_begin = begin;
        v.src_end = i_;
        if (numbers_ == Numbers::Decode && v.kind == Json::Number) read_number(v);
        return v;
    }
    Json value(char c) {
        Json v;
        if (c == '{') {
            const Nest nest(*this);
            v.kind = Json::Object;
            ++i_;
            if (peek() == '}') return ++i_, v;
            for (;;) {
                auto k = string();
                expect(':');
                v.obj.emplace_back(std::move(k), value());
                if (peek() == ',') { ++i_; continue; }
                expect('}');
                return v;
            }
        }
        if (c == '[') {
            const Nest nest(*this);
            v.kind = Json::Array;
            ++i_;
            if (peek() == ']') return ++i_, v;
            for (;;) {
                v.arr.push_back(value());
                if (peek() == ',') { ++i_; continue; }
                expect(']');
                return v;
            }
        }
        if (c == '"') {
            v.kind = Json::String;
            v.str = string();
            return v;
        }
        if (s_.compare(i_, 4, "true") == 0) return i_ += 4, v.kind = Json::Bool, v.num = 1, v;
        if (s_.compare(i_, 5, "false") == 0) return i_ += 5, v.kind = Json::Bool, v;
        if (s_.compare(i_, 4, "null") == 0) return i_ += 4, v;
        const size_t start = i_;
        while (i_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[i_])) || std::strchr("+-.eE", s_[i_])))
            ++i_;
        if (start == i_) fail("bad value");
        v.kind = Json::Number;
        return v;
    }
};

inline Json parse_json(const std::string & text) { return Parser(text).parse(); }

} // namespace tqllm
