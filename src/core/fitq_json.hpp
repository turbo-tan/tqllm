#pragma once

#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace tqllm::fitq::detail {

// Each value keeps its original byte span for the FITQ integrity hashes.
struct Json {
    enum Type { null, boolean, integer, real, string, array, object } type = null;
    std::string_view raw;
    std::string text;
    double number = 0;
    std::vector<Json> elements;
    std::map<std::string, Json, std::less<>> members;
};

Json parse_header(std::string_view text);

} // namespace tqllm::fitq::detail
