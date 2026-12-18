#include "image_cache_key.hpp"

#include "fitq_sha256.hpp"

namespace tqllm {

uint64_t hash_image_rgb(int w, int h, int nx, int ny, const uint8_t * rgb, size_t bytes) {
    fitq::Sha256 sha;
    const uint32_t head[4] = {uint32_t(w), uint32_t(h), uint32_t(nx), uint32_t(ny)};
    uint8_t le[16];
    for (int i = 0; i < 4; ++i)
        for (int b = 0; b < 4; ++b) le[i * 4 + b] = uint8_t(head[i] >> (8 * b));
    sha.update({le, sizeof le});
    sha.update({rgb, bytes});
    const auto d = sha.digest();
    uint64_t x = 0;
    for (int i = 0; i < 8; ++i) x = (x << 8) | d[size_t(i)];
    return x ? x : 1ull;
}

ImageBytesDigest image_bytes_digest(const uint8_t * data, size_t n) {
    fitq::Sha256 sha;
    sha.update({data, n});
    return {sha.digest(), n};
}

}  // namespace tqllm
