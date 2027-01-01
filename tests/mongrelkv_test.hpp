// Shared by the source files of test-mongrelkv.
#pragma once

#include <cstdio>

extern int g_failures;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);          \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

void test_fast_load_parity_and_rejection();
void test_mongrelkv_cap_overrides();
int test_mongrelkv_generic_global_gemma4();
void test_mongrelkv_perf_hardening();
