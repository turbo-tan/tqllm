// Environment flag parsing tests (no CUDA): bool tokens, base-10 ints, clamping, live env lookup, and qwen4exp env rules.
#include "env_flags.hpp"
#include "models/qwen/qwen4exp/memory_plan.hpp"

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <string>

using tqllm::env_bool;
using tqllm::env_int;
using tqllm::env_string;
using tqllm::parse_env_bool;
using tqllm::parse_env_int;
using tqllm::parse_prefill_int8_mode;
using tqllm::volta_direct_prefill_ok;
using tqllm::flashnext::VerifyHeadMode;
using tqllm::flashnext::default_kv_host_keep;
using tqllm::flashnext::kv_host_forced;
using tqllm::flashnext::kv_host_on;
using tqllm::flashnext::parse_arena_mb_override;
using tqllm::flashnext::parse_cpu_miss_env;
using tqllm::flashnext::parse_mtp_slots;
using tqllm::flashnext::parse_verify_head_mode;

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

// Live env_string preserves exact non-empty strings and falls back on unset, empty, or invalid names.
static void live_env_string() {
    EnvGuard guard;
    check(set_test_env(nullptr), "unset str var");
    check(env_string(kTestVar).empty(), "unset str empty");
    check(env_string(kTestVar, "auto") == "auto", "unset str fallback");

#ifndef _WIN32
    check(set_test_env(""), "set empty str");
    check(env_string(kTestVar).empty(), "empty str returns empty");
    check(env_string(kTestVar, "auto") == "auto", "empty str returns fallback");
#endif

    check(set_test_env("qsa-q8"), "set str");
    check(env_string(kTestVar, "bf16") == "qsa-q8", "live str value");
    check(env_string(nullptr, "def") == "def", "null str name returns def");
    check(env_string("", "def") == "def", "empty str name returns def");
}

// Fixed qwen4exp env flag parsing behaviors: TQFN_PREFILL_INT8=0, TQFN_ARENA_MB="", KV host/keep, MTP, verify head, CPU miss.
static void qwen4exp_env_rules() {
    // TQFN_PREFILL_INT8=0 (and empty/invalid) must NOT disable volta_direct on non-MMA cards.
    check(parse_prefill_int8_mode(nullptr) == 0, "prefill_int8 unset -> 0");
    check(parse_prefill_int8_mode("") == 0, "prefill_int8 empty -> 0");
    check(parse_prefill_int8_mode("0") == 0, "prefill_int8=0 -> 0");
    check(parse_prefill_int8_mode("bad") == 0, "prefill_int8 invalid -> 0");
    check(parse_prefill_int8_mode("1") == 1, "prefill_int8=1 -> 1");
    check(parse_prefill_int8_mode("2") == 2, "prefill_int8=2 -> 2");
    check(parse_prefill_int8_mode("3") == 3 && parse_prefill_int8_mode("4") == 4, "prefill_int8=3 / 4 keep the v3 GEMM");
    check(parse_prefill_int8_mode("9") == 4, "prefill_int8=9 clamped to 4");
    check(volta_direct_prefill_ok(false, parse_prefill_int8_mode("0"), 2048, 2048),
          "TQFN_PREFILL_INT8=0 preserves volta_direct");
    check(volta_direct_prefill_ok(false, parse_prefill_int8_mode(""), 2048, 2048),
          "TQFN_PREFILL_INT8='' preserves volta_direct");
    check(!volta_direct_prefill_ok(false, parse_prefill_int8_mode("1"), 2048, 2048),
          "TQFN_PREFILL_INT8=1 disables volta_direct");
    check(!volta_direct_prefill_ok(true, parse_prefill_int8_mode("0"), 2048, 2048),
          "MMA cards disable volta_direct");

    // TQFN_ARENA_MB="" / 0 / negative / invalid returns 0 so the default arena rule stands.
    check(parse_arena_mb_override(nullptr) == 0, "arena_mb unset -> 0");
    check(parse_arena_mb_override("") == 0, "arena_mb empty -> 0");
    check(parse_arena_mb_override("  ") == 0, "arena_mb whitespace -> 0");
    check(parse_arena_mb_override("bad") == 0, "arena_mb invalid -> 0");
    check(parse_arena_mb_override("0") == 0, "arena_mb=0 -> 0");
    check(parse_arena_mb_override("-64") == 0, "arena_mb=-64 -> 0");
    check(parse_arena_mb_override(" 512 ") == 512, "arena_mb=512 -> 512");

    // TQFN_MTP_SLOTS falls back on empty/invalid and clamps to [1, experts].
    check(parse_mtp_slots(nullptr, 256, 512) == 256, "mtp_slots unset -> default");
    check(parse_mtp_slots("", 256, 512) == 256, "mtp_slots empty -> default");
    check(parse_mtp_slots("bad", 64, 512) == 64, "mtp_slots invalid -> default");
    check(parse_mtp_slots("0", 256, 512) == 1, "mtp_slots=0 clamped to 1");
    check(parse_mtp_slots("128", 256, 512) == 128, "mtp_slots=128");
    check(parse_mtp_slots("9999", 256, 512) == 512, "mtp_slots clamped to experts");

    // TQFN_KV_HOST & TQFN_KV_HOST_KEEP preserve auto/defaults on empty/invalid and accept bool/int overrides.
    check(!kv_host_forced(nullptr) && !kv_host_forced("") && !kv_host_forced("auto") && !kv_host_forced("AUTO") &&
          !kv_host_forced("bogus"), "kv_host_forced ignores unset/empty/auto/invalid");
    check(kv_host_forced("0") && kv_host_forced("1") && kv_host_forced("off") && kv_host_forced("true"),
          "kv_host_forced accepts bool tokens");
    check(kv_host_on("auto", true, false) && !kv_host_on("auto", true, true), "kv_host_on auto");
    check(!kv_host_on("off", true, false) && kv_host_on("on", true, true), "kv_host_on off/on");
    check(kv_host_on("bogus", true, false) && !kv_host_on("bogus", true, true), "kv_host_on invalid preserves default");
    check(default_kv_host_keep(true, "") == 16384 && default_kv_host_keep(false, "") == 32768,
          "kv_host_keep empty preserves default");
    check(default_kv_host_keep(false, "bad", 1088) == 65536, "kv_host_keep invalid preserves compact-kv default");
    check(default_kv_host_keep(true, "-10") == 0 && default_kv_host_keep(true, "8192") == 8192,
          "kv_host_keep clamps negative and accepts valid int");

    // TQFN_VERIFY_HEAD handles 0/off/false, u4h, k3, and empty/default.
    check(parse_verify_head_mode(nullptr) == VerifyHeadMode::K3, "verify_head unset -> K3");
    check(parse_verify_head_mode("") == VerifyHeadMode::K3, "verify_head empty -> K3");
    check(parse_verify_head_mode("k3") == VerifyHeadMode::K3, "verify_head=k3 -> K3");
    check(parse_verify_head_mode(" u4h ") == VerifyHeadMode::U4h, "verify_head=u4h -> U4h");
    check(parse_verify_head_mode("U4H") == VerifyHeadMode::U4h, "verify_head=U4H -> U4h");
    check(parse_verify_head_mode("0") == VerifyHeadMode::Off, "verify_head=0 -> Off");
    check(parse_verify_head_mode("off") == VerifyHeadMode::Off, "verify_head=off -> Off");

    // TQFN_CPU_MISS returns -1 when unset, empty, or invalid; >= 0 when explicitly set.
    check(parse_cpu_miss_env(nullptr) == -1, "TQFN_CPU_MISS unset -> -1");
    check(parse_cpu_miss_env("") == -1, "TQFN_CPU_MISS empty -> -1");
    check(parse_cpu_miss_env("bad") == -1, "TQFN_CPU_MISS invalid -> -1");
    check(parse_cpu_miss_env("-5") == -1, "TQFN_CPU_MISS -5 clamped to -1");
    check(parse_cpu_miss_env("0") == 0, "TQFN_CPU_MISS=0 -> 0");
    check(parse_cpu_miss_env("6") == 6, "TQFN_CPU_MISS=6 -> 6");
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
        {"live_env_string", live_env_string},
        {"qwen4exp_env_rules", qwen4exp_env_rules},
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
