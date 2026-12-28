// FNT trellis formats on the CPU (docs/reference/formats.md "FNT"): every type id 330-346 and 380-386 has the right rate, scale group and
// block size, and dequantize_host gives the bits of an independent decoder written from the format text (single
// bits at a time). No GPU.
#include "dequant.hpp"
#include "gguf.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace tqllm;
namespace {
struct Type { uint32_t id; int kb, group; bool mix; };
const Type kTypes[] = {{330, 4, 640, false}, {331, 5, 640, false}, {332, 6, 640, false}, {333, 7, 640, false},
                       {334, 4, 512, false}, {335, 5, 512, false}, {336, 6, 512, false}, {337, 7, 512, false},
                       {338, 4, 640, true},  {339, 5, 640, true},  {340, 6, 640, true},  {341, 7, 640, true},
                       {342, 8, 512, false}, {343, 2, 512, false}, {344, 3, 512, false}, {345, 2, 640, false}, {346, 3, 640, false},
                       {380, 2, 768, false}, {381, 3, 768, false}, {382, 4, 768, false}, {383, 5, 768, false},
                       {384, 6, 768, false}, {385, 7, 768, false}, {386, 8, 768, false}};
const uint32_t kSigns[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};

float code_value(uint32_t w, int e) {
    const uint32_t y = (w * 0x9E3779B1u + 0x7F4A7C15u) % 65536u;
    const uint32_t z = y * 0x2C1B3C6Du + 0x9E3779B9u, z2 = z * 0x297A2D39u + 0x7F4A7C15u;
    const uint16_t a = uint16_t(((z >> (16 * e)) & 0x8FFFu) ^ 0x3B60u), b = uint16_t(((z2 >> (16 * e)) & 0x8FFFu) ^ 0x3B60u);
    return half_to_float(float_to_half(half_to_float(a) + half_to_float(b)));
}
// one 128-weight stream -> plain-basis weights
void decode_block(const uint8_t * s, int kb, float scale, float * v) {
    const int nbits = kb * 64;
    for (int p = 0; p < 64; ++p) {
        uint32_t w = 0;
        for (int i = 15; i >= 0; --i) { const int bit = (p * kb + i) % nbits; w = w << 1 | ((s[bit / 8] >> (bit % 8)) & 1u); }
        v[2 * p] = code_value(w, 0) * scale; v[2 * p + 1] = code_value(w, 1) * scale;
    }
    for (int h = 1; h < 128; h *= 2)
        for (int i = 0; i < 128; ++i)
            if (!(i & h)) { const float a = v[i], b = v[i + h]; v[i] = a + b; v[i + h] = a - b; }
    for (int i = 0; i < 128; ++i) v[i] = v[i] * 0.08838834764831845f * ((kSigns[i / 32] >> (i % 32)) & 1u ? -1.f : 1.f);
}
}  // namespace

int main() {
    int fails = 0;
    auto check = [&](bool ok, uint32_t t, const char * what) { if (!ok) { ++fails; std::printf("type %u: %s\n", t, what); } };
    for (uint32_t t : {306u, 307u, 308u, 329u, 347u, 350u, 379u, 387u}) check(!gguf_is_fnt(t), t, "taken for an FNT type");
    for (const Type & T : kTypes) {
        check(gguf_is_fnt(T.id) && gguf_is_trellis(T.id), T.id, "not an FNT type");
        check(gguf_fnt_kb(T.id) == T.kb && gguf_fnt_group(T.id) == T.group && gguf_fnt_mix(T.id) == T.mix, T.id, "rate, group or basis");
        uint64_t el = 0, by = 0;
        const size_t gb = 2 + size_t(T.group / 128) * 8 * T.kb;
        check(gguf_block_layout(T.id, el, by) && el == uint64_t(T.group) && by == gb, T.id, "block layout");
        if (T.mix) continue;  // the group-mixed basis: tests/fnt_format.cu
        const int groups = 40;
        std::mt19937 rng(T.id);
        std::vector<uint8_t> raw(groups * gb);
        std::vector<float> want(size_t(groups) * T.group), got(want.size());
        for (int g = 0; g < groups; ++g) {
            uint8_t * b = raw.data() + g * gb;
            for (size_t i = 2; i < gb; ++i) b[i] = uint8_t(g == 0 ? 0 : g == 1 ? 255 : rng());
            const uint16_t s = float_to_half((g % 3 ? 0.01f : -0.37f) * float(g + 1));
            std::memcpy(b, &s, 2);
            for (int k = 0; k < T.group / 128; ++k) decode_block(b + 2 + k * 8 * T.kb, T.kb, half_to_float(s), want.data() + g * T.group + k * 128);
        }
        dequantize_host(T.id, raw.data(), got.data(), int64_t(got.size()));
        check(std::memcmp(got.data(), want.data(), got.size() * 4) == 0, T.id, "dequantize_host differs from the format text");
    }
    std::printf("FNT_TYPES %s (%zu types, %d failures)\n", fails ? "FAIL" : "PASS", std::size(kTypes), fails);
    return fails ? 1 : 0;
}
