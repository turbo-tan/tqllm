// Load-time requantizers for --exact off --dense-bits 6|4 (engine_qwen35_cpu.cpp load_mat): Q4_0, Q4_K and Q6_K
// blocks in the ggml layouts, so the existing Q4Tile4 / Q4KTile4 / Q6Tile4 kernels run them.
#include "cpu_simd_kernels.hpp"
#include "dequant.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace tqllm::cpu_backend {

void q4_0_quantize_block_mse(const float * x, uint8_t * dst) noexcept {
    float amax = 0.0f, mx = 0.0f;
    for (int j = 0; j < 32; ++j) {
        if (std::fabs(x[j]) > amax) {
            amax = std::fabs(x[j]);
            mx = x[j];
        }
    }
    // round-to-max (ggml Q4_0): the largest magnitude maps to -8; smaller scales clip it but round the rest finer
    float best_d = mx / -8.0f, best_err = -1.0f;
    for (int c = 0; c < 16 && amax > 0.0f; ++c) {
        const float d = half_to_float(float_to_half(mx / -8.0f * (1.0f - 0.015625f * static_cast<float>(c))));
        if (d == 0.0f) continue;
        const float id = 1.0f / d;
        float err = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const int q = std::clamp(static_cast<int>(std::nearbyint(x[j] * id)), -8, 7);
            const float e = x[j] - d * static_cast<float>(q);
            err += e * e;
        }
        if (best_err < 0.0f || err < best_err) {
            best_err = err;
            best_d = d;
        }
    }
    const uint16_t hd = float_to_half(best_d);
    std::memcpy(dst, &hd, 2);
    const float id = best_d != 0.0f ? 1.0f / half_to_float(hd) : 0.0f;
    for (int j = 0; j < 16; ++j) {
        const int q0 = std::clamp(static_cast<int>(std::nearbyint(x[j] * id)), -8, 7) + 8;
        const int q1 = std::clamp(static_cast<int>(std::nearbyint(x[j + 16] * id)), -8, 7) + 8;
        dst[2 + j] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
}

CpuMat CpuMat::requant_q4_0(uint32_t src_type, const void * src, int n_cols, int n_rows, CpuFastPool * pool, bool pack_tiles) {
    if (n_cols <= 0 || (n_cols % 32) != 0 || n_rows <= 0) {
        throw std::invalid_argument("requant_q4_0 requires cols divisible by 32");
    }
    const size_t src_rb = ggml_row_bytes(src_type, n_cols);
    const size_t rb = static_cast<size_t>(n_cols / 32) * 18u;
    CpuMat out;
    out.owned_raw.resize(static_cast<size_t>(n_rows) * rb);
    uint8_t * dst = out.owned_raw.as<uint8_t>();
    const uint8_t * s = static_cast<const uint8_t *>(src);
    auto quant_rows = [&](int r0, int r1) {
        std::vector<float> row(static_cast<size_t>(n_cols));
        for (int r = r0; r < r1; ++r) {
            dequantize_host(src_type, s + static_cast<size_t>(r) * src_rb, row.data(), n_cols);
            for (int b = 0; b < n_cols / 32; ++b) {
                q4_0_quantize_block_mse(row.data() + 32 * b, dst + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * 18u);
            }
        }
    };
    if (pool && n_rows >= 64) {
        pool->parallel_chunks(n_rows, 64, quant_rows);
    } else {
        quant_rows(0, n_rows);
    }
    out.init_view(GGML_Q4_0, n_cols, n_rows, out.owned_raw.p, pool, pack_tiles);
    return out;
}

namespace {
// x ~ a * q - b, q in [0, 15], b >= 0 (Q4_K stores the min as a positive offset). Squared error of a given (a, b).
float q4k_sub_err(const float * x, float a, float b) noexcept {
    if (a <= 0.0f) {
        float e = 0.0f;
        for (int j = 0; j < 32; ++j) e += (x[j] + b) * (x[j] + b);
        return e;
    }
    const float ia = 1.0f / a;
    float e = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const int q = std::clamp(static_cast<int>(std::nearbyint((x[j] + b) * ia)), 0, 15);
        const float r = x[j] - (a * static_cast<float>(q) - b);
        e += r * r;
    }
    return e;
}

// best (a, b) for one 32-value sub-block: start scales (max - min) / 15 x {1, 0.95, ..., 0.65}, each refitted twice by
// least squares on the chosen nibbles (b clamped at >= 0)
void q4k_fit_sub(const float * x, float & best_a, float & best_b) noexcept {
    float lo = x[0], hi = x[0];
    for (int j = 1; j < 32; ++j) {
        lo = std::min(lo, x[j]);
        hi = std::max(hi, x[j]);
    }
    lo = std::min(lo, 0.0f);
    best_a = (hi - lo) / 15.0f;
    best_b = -lo;
    if (hi <= lo) {
        best_a = 0.0f;
        return;
    }
    float best_e = q4k_sub_err(x, best_a, best_b);
    for (int c = 0; c < 8; ++c) {
        float a = (hi - lo) / 15.0f * (1.0f - 0.05f * static_cast<float>(c)), b = -lo;
        for (int it = 0; it < 2; ++it) {
            const float ia = 1.0f / a;
            double sq = 0, sx = 0, sqq = 0, sqx = 0;
            for (int j = 0; j < 32; ++j) {
                const int q = std::clamp(static_cast<int>(std::nearbyint((x[j] + b) * ia)), 0, 15);
                sq += q;
                sx += x[j];
                sqq += double(q) * q;
                sqx += double(q) * x[j];
            }
            const double det = 32.0 * sqq - sq * sq;
            if (det <= 0.0) break;
            double na = (32.0 * sqx - sq * sx) / det, nb = (sqq * sx - sq * sqx) / det;  // x ~ na * q + nb (nb: intercept)
            if (nb > 0.0) {  // min must be <= 0: refit the scale alone with b = 0
                nb = 0.0;
                na = sqq > 0.0 ? sqx / sqq : 0.0;
            }
            if (na <= 0.0) break;
            a = static_cast<float>(na);
            b = static_cast<float>(-nb);
            const float e = q4k_sub_err(x, a, b);
            if (e < best_e) {
                best_e = e;
                best_a = a;
                best_b = b;
            }
        }
    }
}
}  // namespace

void q4_k_quantize_superblock(const float * x, uint8_t * dst) noexcept {
    float a[8], b[8], amax = 0.0f, bmax = 0.0f;
    for (int s = 0; s < 8; ++s) {
        q4k_fit_sub(x + 32 * s, a[s], b[s]);
        amax = std::max(amax, a[s]);
        bmax = std::max(bmax, b[s]);
    }
    const uint16_t hd = float_to_half(amax / 63.0f), hm = float_to_half(bmax / 63.0f);
    const float d = half_to_float(hd), dm = half_to_float(hm);
    uint8_t ls[8], lm[8];
    for (int s = 0; s < 8; ++s) {
        ls[s] = static_cast<uint8_t>(d > 0.0f ? std::clamp(static_cast<int>(std::nearbyint(a[s] / d)), 0, 63) : 0);
        lm[s] = static_cast<uint8_t>(dm > 0.0f ? std::clamp(static_cast<int>(std::nearbyint(b[s] / dm)), 0, 63) : 0);
    }
    std::memcpy(dst, &hd, 2);
    std::memcpy(dst + 2, &hm, 2);
    uint8_t * sc = dst + 4;
    std::memset(sc, 0, 12);
    for (int j = 0; j < 8; ++j) {  // ggml get_scale_min_k4 packing
        if (j < 4) {
            sc[j] = ls[j];
            sc[j + 4] = lm[j];
        } else {
            sc[j + 4] = static_cast<uint8_t>((ls[j] & 0xF) | ((lm[j] & 0xF) << 4));
            sc[j - 4] |= static_cast<uint8_t>((ls[j] >> 4) << 6);
            sc[j] |= static_cast<uint8_t>((lm[j] >> 4) << 6);
        }
    }
    uint8_t * q = dst + 16;
    for (int g = 0; g < 4; ++g) {  // 64 values per 32 bytes: low nibbles sub-block 2g, high nibbles 2g + 1
        for (int h = 0; h < 2; ++h) {
            const int s = 2 * g + h;
            const float sa = d * ls[s], sb = dm * lm[s], ia = sa > 0.0f ? 1.0f / sa : 0.0f;
            for (int l = 0; l < 32; ++l) {
                const int v = std::clamp(static_cast<int>(std::nearbyint((x[32 * s + l] + sb) * ia)), 0, 15);
                q[32 * g + l] = static_cast<uint8_t>(h ? (q[32 * g + l] | (v << 4)) : v);
            }
        }
    }
}

CpuMat requant_q4_k(uint32_t src_type, const void * src, int n_cols, int n_rows, CpuFastPool * pool, bool pack_tiles) {
    if (n_cols <= 0 || (n_cols % 256) != 0 || n_rows <= 0) {
        throw std::invalid_argument("requant_q4_k requires cols divisible by 256");
    }
    const size_t src_rb = ggml_row_bytes(src_type, n_cols);
    const size_t rb = static_cast<size_t>(n_cols / 256) * 144u;
    CpuMat out;
    out.owned_raw.resize(static_cast<size_t>(n_rows) * rb);
    uint8_t * dst = out.owned_raw.as<uint8_t>();
    const uint8_t * s = static_cast<const uint8_t *>(src);
    auto quant_rows = [&](int r0, int r1) {
        std::vector<float> row(static_cast<size_t>(n_cols));
        for (int r = r0; r < r1; ++r) {
            dequantize_host(src_type, s + static_cast<size_t>(r) * src_rb, row.data(), n_cols);
            for (int b = 0; b < n_cols / 256; ++b) {
                q4_k_quantize_superblock(row.data() + 256 * b, dst + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * 144u);
            }
        }
    };
    if (pool && n_rows >= 64) {
        pool->parallel_chunks(n_rows, 64, quant_rows);
    } else {
        quant_rows(0, n_rows);
    }
    out.init_view(12u /* GGML_Q4_K */, n_cols, n_rows, out.owned_raw.p, pool, pack_tiles);
    return out;
}

void q6_k_quantize_superblock(const float * x, uint8_t * dst) noexcept {
    float gs[16], gmax = 0.0f;
    for (int g = 0; g < 16; ++g) {  // group scale: the largest magnitude maps to -32, or a slightly smaller scale
        const float * v = x + 16 * g;
        float amax = 0.0f, mx = 0.0f;
        for (int j = 0; j < 16; ++j) {
            if (std::fabs(v[j]) > amax) {
                amax = std::fabs(v[j]);
                mx = v[j];
            }
        }
        float best = mx / -32.0f, best_e = -1.0f;
        for (int c = 0; c < 8 && amax > 0.0f; ++c) {
            const float sc = mx / -32.0f * (1.0f - 0.02f * static_cast<float>(c)), is = 1.0f / sc;
            float e = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const int q = std::clamp(static_cast<int>(std::nearbyint(v[j] * is)), -32, 31);
                const float r = v[j] - sc * static_cast<float>(q);
                e += r * r;
            }
            if (best_e < 0.0f || e < best_e) {
                best_e = e;
                best = sc;
            }
        }
        gs[g] = best;
        gmax = std::max(gmax, std::fabs(best));
    }
    const uint16_t hd = float_to_half(gmax / 127.0f);
    const float d = half_to_float(hd);
    int8_t sc8[16];
    for (int g = 0; g < 16; ++g) {
        sc8[g] = static_cast<int8_t>(d > 0.0f ? std::clamp(static_cast<int>(std::nearbyint(gs[g] / d)), -127, 127) : 0);
    }
    uint8_t * ql = dst;
    uint8_t * qh = dst + 128;
    std::memset(dst, 0, 192);
    std::memcpy(dst + 192, sc8, 16);
    std::memcpy(dst + 208, &hd, 2);
    for (int p = 0; p < 256; ++p) {
        const float s = d * static_cast<float>(sc8[p / 16]);
        const int v = s != 0.0f ? std::clamp(static_cast<int>(std::nearbyint(x[p] / s)), -32, 31) + 32 : 32;
        const int n = p / 128, k = (p % 128) / 32, l = p % 32;  // ggml Q6_K packing (dequant q6k)
        uint8_t & lo = ql[64 * n + l + (k & 1) * 32];
        lo = static_cast<uint8_t>(lo | ((v & 0xF) << ((k >> 1) * 4)));
        qh[32 * n + l] = static_cast<uint8_t>(qh[32 * n + l] | ((v >> 4) << (2 * k)));
    }
}

CpuMat requant_q6_k(uint32_t src_type, const void * src, int n_cols, int n_rows, CpuFastPool * pool, bool pack_tiles) {
    if (n_cols <= 0 || (n_cols % 256) != 0 || n_rows <= 0) {
        throw std::invalid_argument("requant_q6_k requires cols divisible by 256");
    }
    const size_t src_rb = ggml_row_bytes(src_type, n_cols);
    const size_t rb = static_cast<size_t>(n_cols / 256) * 210u;
    CpuMat out;
    out.owned_raw.resize(static_cast<size_t>(n_rows) * rb);
    uint8_t * dst = out.owned_raw.as<uint8_t>();
    const uint8_t * s = static_cast<const uint8_t *>(src);
    auto quant_rows = [&](int r0, int r1) {
        std::vector<float> row(static_cast<size_t>(n_cols));
        for (int r = r0; r < r1; ++r) {
            dequantize_host(src_type, s + static_cast<size_t>(r) * src_rb, row.data(), n_cols);
            for (int b = 0; b < n_cols / 256; ++b) {
                q6_k_quantize_superblock(row.data() + 256 * b, dst + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * 210u);
            }
        }
    };
    if (pool && n_rows >= 64) {
        pool->parallel_chunks(n_rows, 64, quant_rows);
    } else {
        quant_rows(0, n_rows);
    }
    out.init_view(14u /* GGML_Q6_K */, n_cols, n_rows, out.owned_raw.p, pool, pack_tiles);
    return out;
}

}  // namespace tqllm::cpu_backend
