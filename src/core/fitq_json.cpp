#include "fitq_json.hpp"
#include "fitq_bits.hpp"

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <locale>
#include <sstream>
#include <utility>
#ifdef __APPLE__
#include <xlocale.h>
#endif

namespace tqllm::fitq::detail {
namespace {

bool digit(char c) { return c >= '0' && c <= '9'; }

void append_codepoint(std::string & out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(char(cp));
    } else if (cp < 0x800) {
        out.push_back(char(0xc0 | (cp >> 6)));
        out.push_back(char(0x80 | (cp & 63)));
    } else if (cp < 0x10000) {
        out.push_back(char(0xe0 | (cp >> 12)));
        out.push_back(char(0x80 | ((cp >> 6) & 63)));
        out.push_back(char(0x80 | (cp & 63)));
    } else {
        out.push_back(char(0xf0 | (cp >> 18)));
        out.push_back(char(0x80 | ((cp >> 12) & 63)));
        out.push_back(char(0x80 | ((cp >> 6) & 63)));
        out.push_back(char(0x80 | (cp & 63)));
    }
}

std::string canonical_real(double number) {
    // Request shortest round-tripping scientific digits, then use FITQ's
    // fixed/scientific cutoffs (which differ from general-format to_chars).
    char buffer[32];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), number, std::chars_format::scientific);
    if (result.ec != std::errc{}) refuse("header JSON", "cannot format fp64 number");
    const std::string_view scientific(buffer, size_t(result.ptr - buffer));
    const size_t e = scientific.find('e');
    const bool negative = scientific.front() == '-';
    const bool negative_exp = scientific[e + 1] == '-';
    int exp = 0;
    std::from_chars(buffer + e + 2, result.ptr, exp);
    if (negative_exp) exp = -exp;
    if (exp < -4 || exp >= 16) return std::string(scientific);

    std::string digits;
    for (char c : scientific.substr(negative, e - negative)) {
        if (c != '.') digits.push_back(c);
    }
    const int point = 1 + exp;
    std::string out = negative ? "-" : "";
    if (point <= 0) {
        out += "0.";
        out.append(-point, '0');
        return out + digits;
    }
    if (size_t(point) >= digits.size()) {
        out += digits;
        out.append(point - digits.size(), '0');
        return out + ".0";
    }
    out.append(digits, 0, point);
    out.push_back('.');
    out.append(digits, point);
    return out;
}

class Parser {
public:
    explicit Parser(std::string_view text) : text_(text) {}

    Json parse() {
        auto root = value(0);
        if (pos_ != text_.size()) fail("unexpected bytes after value");
        return root;
    }

private:
    std::string_view text_;
    size_t pos_ = 0;

    [[noreturn]] void fail(std::string_view why) const {
        refuse("header JSON", std::string(why) + " at byte " + std::to_string(pos_));
    }

    char peek() const { return pos_ < text_.size() ? text_[pos_] : '\0'; }
    char take() {
        if (pos_ == text_.size()) fail("unexpected end");
        return text_[pos_++];
    }
    bool accept(char c) {
        if (peek() != c) return false;
        ++pos_;
        return true;
    }
    void expect(char c) {
        if (!accept(c)) fail(std::string("expected '") + c + "'");
    }
    void literal(std::string_view word) {
        if (!text_.substr(pos_).starts_with(word)) fail("invalid token");
        pos_ += word.size();
    }

    uint32_t unicode_escape() {
        uint32_t cp = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = take();
            if (digit(c)) cp = (cp << 4) + (c - '0');
            else if (c >= 'a' && c <= 'f') cp = (cp << 4) + (c - 'a' + 10);
            else fail("expected lowercase Unicode escape");
        }
        return cp;
    }

    std::string string() {
        expect('"');
        std::string out;
        while (!accept('"')) {
            const char c = take();
            if (c != '\\') {
                if (uint8_t(c) < 0x20 || uint8_t(c) > 0x7e) fail("non-canonical string byte");
                out.push_back(c);
                continue;
            }
            switch (take()) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case 'b': out.push_back('\b'); break;
                case 't': out.push_back('\t'); break;
                case 'n': out.push_back('\n'); break;
                case 'f': out.push_back('\f'); break;
                case 'r': out.push_back('\r'); break;
                case 'u': {
                    uint32_t cp = unicode_escape();
                    if ((cp >= 0x20 && cp <= 0x7e) || cp == 8 || cp == 9 || cp == 10 || cp == 12 || cp == 13) {
                        fail("non-canonical Unicode escape");
                    }
                    if (cp >= 0xd800 && cp <= 0xdbff && text_.substr(pos_).starts_with("\\u")) {
                        const size_t saved = pos_;
                        pos_ += 2;
                        const uint32_t low = unicode_escape();
                        if (low >= 0xdc00 && low <= 0xdfff) cp = 0x10000 + ((cp - 0xd800) << 10) + low - 0xdc00;
                        else pos_ = saved;
                    }
                    // JSON's escaped lone surrogates retain their code-point order too.
                    append_codepoint(out, cp);
                    break;
                }
                default: fail("non-canonical string escape");
            }
        }
        return out;
    }

    void number(Json & out) {
        const size_t start = pos_;
        const bool negative = accept('-');
        const bool zero = accept('0');
        if (!zero && !digit(peek())) fail("expected value");
        if (zero && digit(peek())) fail("leading zero");
        while (digit(peek())) ++pos_;
        bool real = false;
        if (accept('.')) {
            real = true;
            if (!digit(peek())) fail("expected fraction digits");
            while (digit(peek())) ++pos_;
        }
        if (accept('e')) {
            real = true;
            if (!accept('+')) accept('-');
            if (!digit(peek())) fail("expected exponent digits");
            while (digit(peek())) ++pos_;
        }
        if (!real) {
            if (negative && zero) fail("non-canonical integer -0");
            out.type = Json::integer; // opaque metadata may contain integers wider than 64 bits
            return;
        }
        const auto token = text_.substr(start, pos_ - start);
#if defined(__GLIBCXX__) || defined(_MSC_VER) || (defined(_LIBCPP_VERSION) && _LIBCPP_VERSION >= 200000)
        const auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), out.number);
        if (ec != std::errc{} || ptr != token.data() + token.size() ||
            !std::isfinite(out.number) || token != canonical_real(out.number)) {
            fail("non-canonical fp64 number");
        }
#elif defined(__APPLE__)
        const std::string copy(token);
        char * end = nullptr;
        errno = 0;
        out.number = strtod_l(copy.c_str(), &end, nullptr);
        if (end != copy.c_str() + copy.size() || !std::isfinite(out.number) ||
            (errno == ERANGE && out.number == 0.0) || token != canonical_real(out.number)) {
            fail("non-canonical fp64 number");
        }
#else
        std::istringstream input{std::string(token)};
        input.imbue(std::locale::classic());
        if (!(input >> out.number) || !input.eof() ||
            !std::isfinite(out.number) || token != canonical_real(out.number)) {
            fail("non-canonical fp64 number");
        }
#endif
        out.type = Json::real;
    }

    Json value(unsigned depth) {
        if (depth > 512) fail("excessive nesting");
        const size_t start = pos_;
        Json out;
        switch (peek()) {
            case '{': {
                ++pos_;
                out.type = Json::object;
                std::string previous;
                if (accept('}')) break;
                do {
                    auto key = string();
                    if (out.members.contains(key)) fail("duplicate key " + key);
                    // UTF-8 byte sorting preserves code-point order, including for non-BMP keys.
                    if (!out.members.empty() && key < previous) fail("object keys out of order: " + key);
                    expect(':');
                    previous = key;
                    out.members.emplace(std::move(key), value(depth + 1));
                } while (accept(','));
                expect('}');
                break;
            }
            case '[':
                ++pos_;
                out.type = Json::array;
                if (accept(']')) break;
                do { out.elements.push_back(value(depth + 1)); } while (accept(','));
                expect(']');
                break;
            case '"': out.type = Json::string; out.text = string(); break;
            case 't': out.type = Json::boolean; literal("true"); break;
            case 'f': out.type = Json::boolean; literal("false"); break;
            case 'n': literal("null"); break;
            default: number(out); break;
        }
        out.raw = text_.substr(start, pos_ - start);
        return out;
    }
};

} // namespace

Json parse_header(std::string_view text) { return Parser(text).parse(); }

} // namespace tqllm::fitq::detail
