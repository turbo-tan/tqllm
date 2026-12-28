// Environment flag parsing tests (no CUDA): bool tokens, base-10 ints, clamping, and live env lookup.
#include "env_flags.hpp"

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <string>

using tqllm::env_bool;
using tqllm::env_int;
using tqllm::parse_env_bool;
using tqllm::parse_env_int;

static const char * kTestVar = "ENV_FLAGS_TEST_VAR";
static int g_case_failures = 0;

static void check(bool ok, const std::string & what) {
    if (!ok) {
        std::printf("  check failed: %s\n", what.c_str());
        ++g_case_failures;
    }
}

static bool set_test_env(const char * value) {
#ifdef _WIN32
    return _putenv_s(kTestVar, value ? value : "") == 0;
#else
    if (value) {
        return setenv(kTestVar, value, 1) == 0;
    }
    return unsetenv(kTestVar) == 0;
#endif
}

struct EnvGuard {
    bool had_prev = false;
    std::string prev;

    EnvGuard() {
#ifdef _WIN32
        char * p = nullptr;
        if (_dupenv_s(&p, nullptr, kTestVar) == 0 && p) {
            had_prev = true;
            prev = p;
        }
        std::free(p);
#else
        if (const char * p = std::getenv(kTestVar)) {
            had_prev = true;
            prev = p;
        }
#endif
    }

    ~EnvGuard() {
        set_test_env(had_prev ? prev.c_str() : nullptr);
    }
};

// Explicit falsy tokens override def=true so bare std::getenv(...) != nullptr bugs cannot slip through.
static void bool_truthy_falsy_tokens() {
    const char * falsy[] = {"0", "false", "off", "no"};
    for (const char * tok : falsy) {
        check(!parse_env_bool(tok, false), std::string("falsy def=false: ") + tok);
        check(!parse_env_bool(tok, true), std::string("falsy def=true: ") + tok);
    }
    const char * truthy[] = {"1", "true", "on", "yes"};
    for (const char * tok : truthy) {
        check(parse_env_bool(tok, false), std::string("truthy def=false: ") + tok);
        check(parse_env_bool(tok, true), std::string("truthy def=true: ") + tok);
    }
}

// Mixed case and leading/trailing ASCII space, tab, CR, LF are accepted; \v and \f are not trimmed.
static void bool_case_and_whitespace() {
    const char * falsy[] = {"FALSE", "False", "fAlSe", "OFF", "Off", "NO", "No", "  0  ", "\t\r\nOff\n\r\t", " false\t"};
    for (const char * tok : falsy) {
        check(!parse_env_bool(tok, true), std::string("ci/ws falsy: ") + tok);
    }
    const char * truthy[] = {"TRUE", "True", "tRuE", "ON", "On", "YES", "Yes", "  1\t\r\n", "\t\n On  ", " \r\nYes\t "};
    for (const char * tok : truthy) {
        check(parse_env_bool(tok, false), std::string("ci/ws truthy: ") + tok);
    }
    const struct {
        const char * raw;
        const char * label;
    } non_trimmed[] = {
        {"\v1", "\\v1"},
        {"1\v", "1\\v"},
        {"\f0", "\\f0"},
        {"0\f", "0\\f"},
    };
    for (const auto & row : non_trimmed) {
        check(!parse_env_bool(row.raw, false), std::string("non-trimmed ws def=false: ") + row.label);
        check(parse_env_bool(row.raw, true), std::string("non-trimmed ws def=true: ") + row.label);
    }
}

// Null, empty, whitespace-only, and unrecognized tokens return def unchanged.
static void bool_invalid_and_fallback() {
    const char * invalid[] = {nullptr, "", "   \t\r\n  ", "2", "-1", "00", "01", "y", "n", "t", "f",
                              "true1", "1true", "on off", "maybe"};
    for (const char * tok : invalid) {
        const std::string label = tok ? tok : "<null>";
        check(!parse_env_bool(tok, false), "invalid def=false: " + label);
        check(parse_env_bool(tok, true), "invalid def=true: " + label);
    }
}

// Signed, plus-prefixed, leading-zero base-10, whitespace-padded, and int64 boundary values parse exactly.
static void int_valid_and_boundaries() {
    const struct {
        const char * raw;
        long long expected;
    } rows[] = {
        {"0", 0},
        {"-0", 0},
        {"+0", 0},
        {"42", 42},
        {"+42", 42},
        {"-42", -42},
        {"0007", 7},
        {"08", 8},
        {"  -12\t\r\n", -12},
        {"\n\r\t+99 ", 99},
        {"9223372036854775807", LLONG_MAX},
        {"+9223372036854775807", LLONG_MAX},
        {"9223372036854775807 ", LLONG_MAX},
        {"-9223372036854775808", LLONG_MIN},
        {" -9223372036854775808\t", LLONG_MIN},
        {"-000000000000000000001", -1},
    };
    for (const auto & row : rows) {
        check(parse_env_int(row.raw, -12345) == row.expected, std::string("valid int: ") + row.raw);
    }
}

// Values clamp to [lo, hi]; inverted bounds or fallback values return def unclamped.
static void int_clamping_and_bounds() {
    check(parse_env_int("-5", 7, 0, 10) == 0, "clamp low");
    check(parse_env_int("0", 7, 0, 10) == 0, "at low");
    check(parse_env_int("10", 7, 0, 10) == 10, "at high");
    check(parse_env_int("25", 7, 0, 10) == 10, "clamp high");
    check(parse_env_int("5", 7, 3, 3) == 3, "equal bounds clamp");
    check(parse_env_int("5", 7, 10, 0) == 7, "inverted bounds return def");
    check(parse_env_int(nullptr, -1, 0, 10) == -1, "null fallback stays unclamped");
    check(parse_env_int("bad", 99, 0, 10) == 99, "invalid fallback stays unclamped");
    check(parse_env_int("99", 5, LLONG_MIN, LLONG_MAX) == 99, "default full int64 range");
}

// Null, empty, signs-only, hex, trailing garbage, internal whitespace, and int64 overflow return def.
static void int_invalid_and_overflow() {
    const char * invalid[] = {
        nullptr,
        "",
        "   \t\r\n  ",
        "+",
        "+ ",
        "-",
        "+ 1",
        "- 1",
        "+-1",
        "++1",
        "--1",
        "0x10",
        "0X10",
        "+0x10",
        "-0x10",
        "0b10",
        "10u",
        "12abc",
        "12.3",
        "12 34",
        "1e5",
        "abc",
        "\v12",
        "12\f",
        "9223372036854775808",
        "+9223372036854775808",
        "-9223372036854775809",
        "999999999999999999999999999999",
        "-999999999999999999999999999999",
    };
    for (const char * tok : invalid) {
        const std::string label = tok ? tok : "<null>";
        check(parse_env_int(tok, -777) == -777, "invalid int: " + label);
    }
}

// parse_env_int preserves the caller's errno across valid, invalid, and overflowing parses.
static void int_preserves_errno() {
    errno = EDOM;
    {
        const long long v = parse_env_int("42", -1);
        const int err = errno;
        check(v == 42, "errno valid parse value");
        check(err == EDOM, "errno preserved on valid parse");
    }
    errno = EDOM;
    {
        const long long v = parse_env_int("9223372036854775808", -1);
        const int err = errno;
        check(v == -1, "errno overflow fallback");
        check(err == EDOM, "errno preserved on overflow");
    }
    errno = 0;
    {
        const long long v = parse_env_int("9223372036854775808", -1);
        const int err = errno;
        check(v == -1, "errno=0 overflow fallback");
        check(err == 0, "errno=0 preserved on overflow");
    }
    errno = EDOM;
    {
        const long long v = parse_env_int("bad", -1);
        const int err = errno;
        check(v == -1, "errno invalid fallback");
        check(err == EDOM, "errno preserved on invalid parse");
    }
}

// Live env_bool covers unset, empty, falsy override when def=true, truthy, invalid, and null/empty var name.
static void live_env_bool() {
    EnvGuard guard;
    check(set_test_env(nullptr), "unset var");
    check(!env_bool(kTestVar, false), "unset def=false");
    check(env_bool(kTestVar, true), "unset def=true");

    // On Windows CRT, _putenv_s(name, "") deletes the variable; parse_env_bool("", ...) covers empty strings there.
#ifndef _WIN32
    check(set_test_env(""), "set empty");
    check(!env_bool(kTestVar, false), "empty def=false");
    check(env_bool(kTestVar, true), "empty def=true");
#endif

    const char * falsy[] = {"0", "false", "OFF", " No "};
    for (const char * tok : falsy) {
        check(set_test_env(tok), std::string("set falsy: ") + tok);
        check(!env_bool(kTestVar, true), std::string("live falsy def=true: ") + tok);
    }
    const char * truthy[] = {" 1 ", "TRUE", "on", "\tYes\n"};
    for (const char * tok : truthy) {
        check(set_test_env(tok), std::string("set truthy: ") + tok);
        check(env_bool(kTestVar, false), std::string("live truthy def=false: ") + tok);
    }
    check(set_test_env("invalid"), "set invalid");
    check(!env_bool(kTestVar, false), "live invalid def=false");
    check(env_bool(kTestVar, true), "live invalid def=true");

    check(!env_bool(nullptr, false) && env_bool(nullptr, true), "null name returns def");
    check(!env_bool("", false) && env_bool("", true), "empty name returns def");
}

// Live env_int covers unset, empty, valid, clamping, hex rejection, inverted bounds, and null/empty var name.
static void live_env_int() {
    EnvGuard guard;
    check(set_test_env(nullptr), "unset int var");
    check(env_int(kTestVar, -9) == -9, "unset int returns def");

    // On Windows CRT, _putenv_s(name, "") deletes the variable; parse_env_int("", ...) covers empty strings there.
#ifndef _WIN32
    check(set_test_env(""), "set empty int");
    check(env_int(kTestVar, -9) == -9, "empty int returns def");
#endif

    check(set_test_env("  42\t"), "set 42");
    check(env_int(kTestVar, -9) == 42, "live int 42");

    check(set_test_env("-5"), "set -5");
    check(env_int(kTestVar, -9, 0, 10) == 0, "live int clamp low");

    check(set_test_env("99"), "set 99");
    check(env_int(kTestVar, -9, 0, 10) == 10, "live int clamp high");
    check(env_int(kTestVar, -9, 10, 0) == -9, "live int inverted bounds");

    check(set_test_env("0x10"), "set hex");
    check(env_int(kTestVar, -9) == -9, "live int rejects hex");

    check(env_int(nullptr, 7) == 7, "null int name returns def");
    check(env_int("", 7) == 7, "empty int name returns def");
}

int main() {
    const struct {
        const char * name;
        void (*run)();
    } cases[] = {
        {"bool_truthy_falsy_tokens", bool_truthy_falsy_tokens},
        {"bool_case_and_whitespace", bool_case_and_whitespace},
        {"bool_invalid_and_fallback", bool_invalid_and_fallback},
        {"int_valid_and_boundaries", int_valid_and_boundaries},
        {"int_clamping_and_bounds", int_clamping_and_bounds},
        {"int_invalid_and_overflow", int_invalid_and_overflow},
        {"int_preserves_errno", int_preserves_errno},
        {"live_env_bool", live_env_bool},
        {"live_env_int", live_env_int},
    };
    int failed = 0;
    for (const auto & c : cases) {
        g_case_failures = 0;
        c.run();
        if (g_case_failures == 0) {
            std::printf("PASS %s\n", c.name);
        } else {
            std::printf("FAIL %s: %d check(s) failed\n", c.name, g_case_failures);
            ++failed;
        }
    }
    return failed == 0 ? 0 : 1;
}
