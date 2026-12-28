#pragma once
// Matrices stored as groups of weights, each an FP16 scale followed by its code bytes (the trellis formats FNT and TQT).
// At run time the codes and the scales are two planes, both [rows][groups per row]: any row range is a matrix of its own.
#include "weight_format.hpp"

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm::formats {
struct ScaledGroups {
    uint32_t type;      // GGUF type
    int group;          // weights per scale
    size_t code_bytes;  // per group

    // 0 when a row does not end on a group
    size_t groups_per_row(int cols) const { return cols > 0 && cols % group == 0 ? size_t(cols / group) : 0; }
    size_t row_bytes(int cols) const { return groups_per_row(cols) * code_bytes; }
    size_t aux_row_bytes(int cols) const { return groups_per_row(cols) * 2; }

    bool load_into(const char * raw, size_t raw_bytes, int rows, int cols, void * codes, size_t codes_bytes, void * scales, size_t scales_bytes,
                   const WeightFormat * fmt, Mat & out) const {
        const size_t groups = rows > 0 ? size_t(rows) * groups_per_row(cols) : 0;
        if (!raw || !codes || !scales || !groups || raw_bytes != groups * (2 + code_bytes) || codes_bytes < groups * code_bytes ||
            scales_bytes < groups * 2) return false;
        char * c = static_cast<char *>(codes), * s = static_cast<char *>(scales);
        for (size_t g = 0; g < groups; ++g, raw += 2 + code_bytes) {
            std::memcpy(s + g * 2, raw, 2);
            std::memcpy(c + g * code_bytes, raw + 2, code_bytes);
        }
        out = {codes, type, rows, cols, scales, fmt};
        return true;
    }
    Mat load(const std::vector<char> & raw, int rows, int cols, const Upload & up, const WeightFormat * fmt) const {
        const size_t n = rows > 0 ? size_t(rows) : 0;
        std::vector<char> codes(n * row_bytes(cols)), scales(n * aux_row_bytes(cols));
        Mat m;
        if (!load_into(raw.data(), raw.size(), rows, cols, codes.data(), codes.size(), scales.data(), scales.size(), fmt, m))
            throw std::invalid_argument(std::string(fmt->name()) + ": invalid matrix shape or byte count");
        m.p = up(codes.data(), codes.size());
        m.aux = up(scales.data(), scales.size());
        return m;
    }
};
}  // namespace tqllm::formats
