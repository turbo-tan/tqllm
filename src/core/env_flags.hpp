#pragma once
// Pure host helpers for parsing boolean and base-10 integer environment overrides (no CUDA).

#include <cerrno>
#include <climits>
#include <cstdlib>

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

// Uses _dupenv_s on Windows (avoids C4996 and static-buffer lifetime issues). On POSIX, callers must not race
// std::getenv with concurrent setenv/unsetenv (read during startup or while the environment is immutable).
inline bool env_bool(const char * name, bool def) {
    if (!name || !*name) {
        return def;
    }
#ifdef _WIN32
    char * buf = nullptr;
    if (_dupenv_s(&buf, nullptr, name) != 0 || !buf) {
        std::free(buf);
        return def;
    }
    const bool result = parse_env_bool(buf, def);
    std::free(buf);
    return result;
#else
    return parse_env_bool(std::getenv(name), def);
#endif
}

// Parses a base-10 signed integer and clamps valid values to [lo, hi]. Returns def unclamped on invalid input,
// inverted bounds (lo > hi), or long long overflow (ERANGE is treated as invalid rather than clamped).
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
    const char * digits = begin;
    if (*digits == '+' || *digits == '-') {
        ++digits;
    }
    if (digits == end || !env_flags_detail::is_ascii_digit(*digits)) {
        return def;
    }
    const int saved_errno = errno;
    errno = 0;
    char * parsed_end = nullptr;
    const long long value = std::strtoll(begin, &parsed_end, 10);
    const int parse_errno = errno;
    errno = saved_errno;
    if (parse_errno == ERANGE || parsed_end != end) {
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
    if (!name || !*name) {
        return def;
    }
#ifdef _WIN32
    char * buf = nullptr;
    if (_dupenv_s(&buf, nullptr, name) != 0 || !buf) {
        std::free(buf);
        return def;
    }
    const long long result = parse_env_int(buf, def, lo, hi);
    std::free(buf);
    return result;
#else
    return parse_env_int(std::getenv(name), def, lo, hi);
#endif
}

}  // namespace tqllm
