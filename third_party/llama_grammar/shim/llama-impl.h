#pragma once
// tqLLM shim: a grammar error is kept for the HTTP answer instead of being logged; an assertion throws instead of aborting.
#include "llama.h"

std::string & gbnf_last_error();
template <class... A> inline void gbnf_error(const char * fmt, A... a) {
    char b[1024];
    if constexpr (sizeof...(a) == 0) std::snprintf(b, sizeof b, "%s", fmt); else std::snprintf(b, sizeof b, fmt, a...);
    auto & e = gbnf_last_error();
    if (e.size() < 4096) e += b;
}
#define LLAMA_LOG_ERROR(...) gbnf_error(__VA_ARGS__)
#define LLAMA_LOG_DEBUG(...) ((void) 0)
#define GGML_ASSERT(x) do { if (!(x)) throw std::runtime_error("grammar: assertion failed: " #x); } while (0)
#define GGML_ABORT(...) throw std::runtime_error("grammar: " __VA_ARGS__)
