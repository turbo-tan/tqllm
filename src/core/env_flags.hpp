#pragma once
// Pure host helpers for parsing boolean and base-10 integer environment overrides (no CUDA).

#include <charconv>
#include <climits>
#include <cstdlib>
#include <string>
#include <system_error>

namespace tqllm {

namespace env_flags_detail {

inline bool is_ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline bool is_ascii_digit(char c) {
    return c >= '0' && c <= '9';
}

inline char ascii_lower(char c) {
    if (c >= 'A' && c <= 'Z') {
        return static_cast<char>(c - 'A' + 'a');
    }
    return c;
}

inline void trim_ascii(const char * raw, const char *& begin, const char *& end) {
    begin = raw;
    while (*begin && is_ascii_space(*begin)) {
        ++begin;
    }
    end = begin;
    while (*end) {
        ++end;
    }
    while (end > begin && is_ascii_space(end[-1])) {
        --end;
    }
}

inline bool eq_ascii_ci(const char * begin, const char * end, const char * lower_lit) {
    const char * p = begin;
    const char * q = lower_lit;
    while (p < end && *q) {
        if (ascii_lower(*p) != *q) {
            return false;
        }
        ++p;
        ++q;
    }
    return p == end && *q == '\0';
}

// Uses _dupenv_s on Windows (avoids C4996 and static-buffer lifetime issues). On POSIX, callers must not race
// std::getenv with concurrent setenv/unsetenv (read during startup or while the environment is immutable).
template <typename T, typename Fn>
inline T with_env_value(const char * name, T def, Fn && fn) {
    if (!name || !*name) {
        return def;
    }
#ifdef _WIN32
    char * buf = nullptr;
    if (_dupenv_s(&buf, nullptr, name) != 0 || !buf) {
        std::free(buf);
        return def;
    }
    const T result = fn(buf);
    std::free(buf);
    return result;
#else
    return fn(std::getenv(name));
#endif
}

}  // namespace env_flags_detail

inline bool parse_env_bool(const char * raw, bool def) {
    if (!raw) {
        return def;
    }
    const char * begin = nullptr;
    const char * end = nullptr;
    env_flags_detail::trim_ascii(raw, begin, end);
    if (begin == end) {
        return def;
    }
    if (env_flags_detail::eq_ascii_ci(begin, end, "0") ||
        env_flags_detail::eq_ascii_ci(begin, end, "false") ||
        env_flags_detail::eq_ascii_ci(begin, end, "off") ||
        env_flags_detail::eq_ascii_ci(begin, end, "no")) {
        return false;
    }
    if (env_flags_detail::eq_ascii_ci(begin, end, "1") ||
        env_flags_detail::eq_ascii_ci(begin, end, "true") ||
        env_flags_detail::eq_ascii_ci(begin, end, "on") ||
        env_flags_detail::eq_ascii_ci(begin, end, "yes")) {
        return true;
    }
    return def;
}

inline bool env_bool(const char * name, bool def) {
    return env_flags_detail::with_env_value(name, def, [def](const char * raw) {
        return parse_env_bool(raw, def);
    });
}

// Parses a base-10 signed integer with std::from_chars (never touches errno) and clamps valid values to [lo, hi].
// Returns def unclamped on invalid input, inverted bounds (lo > hi), or long long overflow (treated as invalid).
inline long long parse_env_int(const char * raw, long long def, long long lo = LLONG_MIN, long long hi = LLONG_MAX) {
    if (lo > hi || !raw) {
        return def;
    }
    const char * begin = nullptr;
    const char * end = nullptr;
    env_flags_detail::trim_ascii(raw, begin, end);
    if (begin == end) {
        return def;
    }
    // std::from_chars rejects leading '+'; allow one only when directly followed by an ASCII digit.
    const char * parse_begin = begin;
    if (*parse_begin == '+') {
        ++parse_begin;
        if (parse_begin == end || !env_flags_detail::is_ascii_digit(*parse_begin)) {
            return def;
        }
    }
    long long value = 0;
    const std::from_chars_result res = std::from_chars(parse_begin, end, value, 10);
    if (res.ec != std::errc{} || res.ptr != end) {
        return def;
    }
    if (value < lo) {
        return lo;
    }
    if (value > hi) {
        return hi;
    }
    return value;
}

inline long long env_int(const char * name, long long def, long long lo = LLONG_MIN, long long hi = LLONG_MAX) {
    return env_flags_detail::with_env_value(name, def, [def, lo, hi](const char * raw) {
        return parse_env_int(raw, def, lo, hi);
    });
}

inline std::string env_string(const char * name, const char * def = "") {
    const std::string fallback(def ? def : "");
    return env_flags_detail::with_env_value(name, fallback, [&fallback](const char * raw) {
        return (raw && *raw) ? std::string(raw) : fallback;
    });
}

}  // namespace tqllm
