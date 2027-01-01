#pragma once
// The few llama.cpp types and macros llama-grammar.cpp needs, without llama.cpp (tqLLM shim).
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

typedef int32_t llama_token;
struct llama_token_data { llama_token id; float logit; float p; };
struct llama_token_data_array { llama_token_data * data; size_t size; int64_t selected; bool sorted; };
