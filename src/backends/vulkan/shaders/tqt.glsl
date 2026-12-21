// TQT / TQT3 (tqt-c2-v1 / tqt3-c1-v1) table-free 18-bit trellis window decode:
// bits 0..17 of `v` -> two unscaled weights (low, high) matching dequantize_host / tqt_decode.cuh.
vec2 tqt_pair(uint v) {
    const uint x = v * 0xDE6C4000u + 0x9F054000u;
    const uint y = (x << 16u) | (x >> 16u);
    const uint z = y * 0x2C1B3C6Du + 0x9E3779B9u;
    const uint z2 = z * 0x297A2D39u + 0x7F4A7C15u;
    const vec2 a = unpackHalf2x16((z & 0x8FFF8FFFu) ^ 0x3B603B60u);
    const vec2 b = unpackHalf2x16((z2 & 0x8FFF8FFFu) ^ 0x3B603B60u);
    return unpackHalf2x16(packHalf2x16(a + b));
}
