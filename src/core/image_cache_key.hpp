#pragma once
// Prompt-cache identity for vision prompts: placeholder tokens (<|image_pad|>) are identical across pictures
// of the same grid size, so cached prefixes also match each image's placement, grid, and content digest.
#include "fitq_sha256.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace tqllm {

struct ImageSpanKey {
    uint32_t at = 0;
    uint32_t count = 0;
    int32_t nx = 0, ny = 0;
    uint64_t key = 0;
    bool operator==(const ImageSpanKey & o) const {
        return at == o.at && count == o.count && nx == o.nx && ny == o.ny && key == o.key;
    }
    bool operator!=(const ImageSpanKey & o) const { return !(*this == o); }
};

// Content key over decoded RGB pixels and target patch grid (never returns 0; 0 means unkeyed). The first 64 bits
// of a SHA-256, not a fast hash: on a shared server a request must not be able to craft an image whose key equals
// another request's (#264), and a SHA-256 prefix needs ~2^64 work for that where FNV-1a needed none.
inline uint64_t hash_image_rgb(int w, int h, int nx, int ny, const uint8_t * rgb, size_t bytes) {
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

// Identity of an encoded image (the request's raw file bytes) for the server's embedding cache: full SHA-256 plus
// length, compared in full on lookup, so two different files never share cached embeddings (#264).
struct ImageBytesDigest {
    std::array<uint8_t, 32> sha{};
    size_t len = 0;
    bool operator==(const ImageBytesDigest & o) const { return len == o.len && sha == o.sha; }
    bool operator!=(const ImageBytesDigest & o) const { return !(*this == o); }
};

inline ImageBytesDigest image_bytes_digest(const uint8_t * data, size_t n) {
    fitq::Sha256 sha;
    sha.update({data, n});
    return {sha.digest(), n};
}

template <class PromptImageLike>
inline std::vector<ImageSpanKey> make_image_span_keys(const std::vector<PromptImageLike> & ims) {
    std::vector<ImageSpanKey> out;
    out.reserve(ims.size());
    for (const auto & im : ims) {
        const uint32_t count = (im.nx > 0 && im.ny > 0) ? uint32_t(im.nx) * uint32_t(im.ny) : 0u;
        out.push_back({uint32_t(im.at), count, int32_t(im.nx), int32_t(im.ny), im.key});
    }
    std::sort(out.begin(), out.end(), [](const ImageSpanKey & a, const ImageSpanKey & b) { return a.at < b.at; });
    return out;
}

// Largest prefix within `tok_limit` (already verified equal in token ids) that also matches image spans.
// An image at position `at < limit` matches iff both sides have identical (at, nx, ny, key) with key != 0
// and the full placeholder span [at, at + count) fits inside [0, limit).
inline uint32_t image_prefix_limit(const std::vector<ImageSpanKey> & prev,
                                   const std::vector<ImageSpanKey> & cur,
                                   uint32_t tok_limit) {
    uint32_t limit = tok_limit;
    for (size_t i = 0; i < prev.size() || i < cur.size(); ++i) {
        const uint32_t pa = i < prev.size() ? prev[i].at : std::numeric_limits<uint32_t>::max();
        const uint32_t ca = i < cur.size() ? cur[i].at : std::numeric_limits<uint32_t>::max();
        const uint32_t first_at = std::min(pa, ca);
        if (first_at >= limit) break;
        if (i < prev.size() && i < cur.size() &&
            prev[i] == cur[i] && prev[i].key != 0 &&
            uint64_t(prev[i].at) + prev[i].count <= limit) {
            continue;
        }
        limit = std::min(limit, first_at);
        break;
    }
    return limit;
}

inline std::vector<ImageSpanKey> clip_image_spans(const std::vector<ImageSpanKey> & imgs, uint32_t limit) {
    std::vector<ImageSpanKey> out;
    for (const auto & im : imgs) {
        if (uint64_t(im.at) + im.count <= limit) out.push_back(im);
    }
    return out;
}

inline uint32_t pc_shared_prefix(const std::vector<uint32_t> & seq, const std::vector<ImageSpanKey> & seq_imgs,
                                 bool live, uint32_t snap,
                                 const std::vector<uint32_t> & prompt, const std::vector<ImageSpanKey> & cur_imgs) {
    const auto P = uint32_t(prompt.size());
    auto shared = [&](uint32_t n) {
        return n > 0 && n < P && n <= seq.size() && std::equal(seq.begin(), seq.begin() + n, prompt.begin()) &&
               image_prefix_limit(seq_imgs, cur_imgs, n) == n;
    };
    if (live && shared(uint32_t(seq.size()))) return uint32_t(seq.size());
    return shared(snap) ? snap : 0;
}

inline uint32_t pc_shared_prefix(const std::vector<uint32_t> & seq, const std::vector<ImageSpanKey> & seq_imgs,
                                 bool live, uint32_t snap, uint32_t sys, uint32_t anchor,
                                 const std::vector<uint32_t> & prompt, const std::vector<ImageSpanKey> & cur_imgs) {
    return std::max({pc_shared_prefix(seq, seq_imgs, live, snap, prompt, cur_imgs),
                     pc_shared_prefix(seq, seq_imgs, false, sys, prompt, cur_imgs),
                     pc_shared_prefix(seq, seq_imgs, false, anchor, prompt, cur_imgs)});
}

}  // namespace tqllm
