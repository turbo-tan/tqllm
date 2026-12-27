#pragma once
// Compressed-tensors MXFP4 (interleaved nibbles + separate E8M0 scales) -> ggml split-half MXFP4 repacker.
#include <cstdint>
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define TQLLM_HF_HAS_SSE2 1
#endif

namespace tqllm {

// Repack compressed-tensors interleaved MXFP4 nibbles (2i in low, 2i+1 in high) + separate E8M0 scales
// to ggml split-half MXFP4 blocks (1B E8M0 scale + 16B nibbles: elem j in low, elem j+16 in high).
inline void hf_repack_mxfp4_blocks(const uint8_t * wp, const uint8_t * sp, uint8_t * dst, uint64_t nblk) noexcept {
#ifdef TQLLM_HF_HAS_SSE2
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i mf0 = _mm_set1_epi8(char(0xF0));
#endif
    for (uint64_t i = 0; i < nblk; ++i) {
        const uint8_t * src = wp + i * 16u;
        uint8_t * o = dst + i * 17u;
        o[0] = sp[i];
#ifdef TQLLM_HF_HAS_SSE2
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src));
        const __m128i hi = _mm_srli_si128(v, 8);
        const __m128i lo_nib = _mm_or_si128(_mm_and_si128(v, m0f),
                                            _mm_slli_epi16(_mm_and_si128(hi, m0f), 4));
        const __m128i hi_nib = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(v, 4), m0f),
                                            _mm_and_si128(hi, mf0));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(o + 1), _mm_unpacklo_epi8(lo_nib, hi_nib));
#else
        for (int k = 0; k < 8; ++k) {
            const uint8_t a = src[k];
            const uint8_t c = src[8 + k];
            o[1 + 2 * k]     = uint8_t((a & 0x0Fu) | ((c & 0x0Fu) << 4));
            o[1 + 2 * k + 1] = uint8_t((a >> 4)    | (c & 0xF0u));
        }
#endif
    }
}

}  // namespace tqllm

#undef TQLLM_HF_HAS_SSE2
