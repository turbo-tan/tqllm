#pragma once
// tqLLM shim: the three string helpers of llama.cpp common/common.{h,cpp} that json-schema-to-grammar.cpp uses.
#include <sstream>
#include <string>
#include <vector>

#define COMMON_RECURSIVE_LIMIT 128

static inline std::string string_join(const std::vector<std::string> & values, const std::string & separator) {
    std::string r;
    for (size_t i = 0; i < values.size(); ++i) { if (i) r += separator; r += values[i]; }
    return r;
}
static inline std::vector<std::string> string_split(const std::string & str, const std::string & delimiter) {
    std::vector<std::string> parts;
    size_t start = 0;
    for (size_t end; (end = str.find(delimiter, start)) != std::string::npos; start = end + delimiter.size()) parts.push_back(str.substr(start, end - start));
    parts.push_back(str.substr(start));
    return parts;
}
static inline std::string string_repeat(const std::string & str, size_t n) {
    std::string r;
    r.reserve(str.size() * n);
    while (n--) r += str;
    return r;
}
