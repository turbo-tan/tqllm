#include "vk_iq.hpp"
#include "gguf.hpp"
#include <cstring>
#include <stdexcept>

namespace tqllm::vk {
namespace {
const uint64_t iq2xxs_grid[256] = {
#include "../../formats/weight/iq2xxs_grid.inc"
};
const uint64_t iq2xs_grid[512] = {
#include "../../formats/weight/iq2xs_grid.inc"
};
const uint64_t iq2s_grid[1024] = {
#include "../../formats/weight/iq2s_grid.inc"
};
const uint64_t iq1s_grid[2048] = {
#include "../../formats/weight/iq1s_grid.inc"
};
const uint32_t iq3xxs_grid[256] = {
#include "../../formats/weight/iq3xxs_grid.inc"
};
const uint32_t iq3s_grid[512] = {
#include "../../formats/weight/iq3s_grid.inc"
};
const uint8_t ksigns_iq2xs[128] = {
#include "../../formats/weight/ksigns_iq2xs.inc"
};
const int8_t kvalues_iq4nl[16] = {
#include "../../formats/weight/kvalues_iq4nl.inc"
};
template<size_t N> void put64(std::vector<uint32_t> & t, const uint64_t (&g)[N]) {
    for (uint64_t v : g) { t.push_back(uint32_t(v)); t.push_back(uint32_t(v >> 32)); }
}
}  // namespace

std::vector<uint32_t> iq_tables() {
    std::vector<uint32_t> t;
    put64(t, iq2xxs_grid);  // 0
    put64(t, iq2xs_grid);   // 512
    put64(t, iq2s_grid);    // 1536
    put64(t, iq1s_grid);    // 3584
    t.insert(t.end(), std::begin(iq3xxs_grid), std::end(iq3xxs_grid));  // 7680
    t.insert(t.end(), std::begin(iq3s_grid), std::end(iq3s_grid));      // 7936
    for (uint8_t s : ksigns_iq2xs) t.push_back(s);                        // 8448
    for (int8_t k : kvalues_iq4nl) t.push_back(uint32_t(int32_t(k)));    // 8576
    if (t.size() != 8592) throw std::logic_error("IQ tables: layout changed (shaders/iq.glsl IQT_* offsets)");
    return t;
}

bool iq_type(uint32_t t) {
    return t == GGML_IQ1_S || t == GGML_IQ1_M || t == GGML_IQ2_XXS || t == GGML_IQ2_XS || t == GGML_IQ2_S || t == GGML_IQ3_XXS ||
           t == GGML_IQ3_S || t == GGML_IQ4_XS;
}
uint32_t iq_block_bytes(uint32_t t) {
    switch (t) {
    case GGML_IQ2_XXS: return 66; case GGML_IQ2_XS: return 74; case GGML_IQ2_S: return 82; case GGML_IQ3_XXS: return 98;
    case GGML_IQ3_S: return 110; case GGML_IQ1_S: return 50; case GGML_IQ1_M: return 56; case GGML_IQ4_XS: return 136;
    default: throw std::invalid_argument("not an IQ type: " + std::to_string(t));
    }
}
std::string iq_suffix(uint32_t t) {
    switch (t) {
    case GGML_IQ2_XXS: return "iq2_xxs"; case GGML_IQ2_XS: return "iq2_xs"; case GGML_IQ2_S: return "iq2_s";
    case GGML_IQ3_XXS: return "iq3_xxs"; case GGML_IQ3_S: return "iq3_s"; case GGML_IQ1_S: return "iq1_s";
    case GGML_IQ1_M: return "iq1_m"; case GGML_IQ4_XS: return "iq4_xs";
    default: throw std::invalid_argument("not an IQ type: " + std::to_string(t));
    }
}
}  // namespace tqllm::vk
