#pragma once
// Device bytes of one image encode (Qwen3-VL ViT + 2x2 merger, vision.cpp), CUDA-free so tests/vision_plan.cpp checks it.
// The encoder allocates its per-image buffers from these sizes, and the server asks the engine for this much free memory
// before the encode (Model::lend_device_memory): a card full of expert banks and a long conversation's K/V had ~300 MB
// free, and a 4096-token image's buffers (~1 GB) failed to allocate (HTTP 500 "vision: out of memory").
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tqllm {

struct VisionShape {
    int embd = 0, ff = 0, patch = 0, proj = 0, merge = 2;
    int qblock = 1024;  // attention query block (scores qblock x N FP32)
};

// One encode's device buffers for N patches (N / merge^2 output tokens), in bytes.
struct VisionBuffers {
    size_t cols, pos, x, t, qkv, a, f, h, s, out;
    size_t total() const { return cols + pos + x + t + qkv + a + f + h + s + out; }
};

inline VisionBuffers vision_buffers(const VisionShape & v, int patches) {
    const size_t N = size_t(std::max(patches, 0)), D = size_t(v.embd), kk = size_t(3) * v.patch * v.patch;
    const size_t m2 = size_t(v.merge) * v.merge;
    VisionBuffers b;
    b.cols = N * kk * 4;
    b.pos = N * 2 * 4;
    b.x = N * D * 4;
    b.t = N * D * 4;
    b.qkv = N * 3 * D * 4;
    b.a = N * D * 4;
    b.f = N * std::max(size_t(v.ff), D) * 4;
    b.h = N * std::max(size_t(v.ff), m2 * D) * 2;
    b.s = size_t(v.qblock) * N * 4;
    b.out = N / m2 * size_t(v.proj) * 4;
    return b;
}

// What an encode needs free on the device: its buffers, the previous image's output (alive until the new one is made),
// the embedding copy the server keeps for the prompt, and a margin for allocation rounding and cuBLAS.
constexpr size_t kVisionMarginBytes = size_t(128) << 20;
inline size_t vision_encode_need(const VisionShape & v, int patches) {
    const VisionBuffers b = vision_buffers(v, patches);
    return b.total() + 2 * b.out + kVisionMarginBytes;
}

// ---- DeepSeek-V4.1 vision (deepseek41v): grid sizing & device workspace budget ----

// Explicit half-to-even rounding (matches Python round() / PIL ImageOps.pad regardless of FP rounding mode).
inline int ds41_round_half_even(double x) {
    const double fl = std::floor(x);
    const double frac = x - fl;
    if (frac > 0.5) return int(fl) + 1;
    if (frac < 0.5) return int(fl);
    const int64_t lo = int64_t(fl);
    return int((lo & 1) ? (lo + 1) : lo);
}

// LLM token count emitted by deepseek41v for a patch-aligned image of size (bw, bh):
// [START] + ny * (nx image tokens + [NEWLINE]) + [END].
inline int ds41_image_token_count(int bh, int bw, int patch, int merge) {
    if (bh <= 0 || bw <= 0 || patch <= 0 || merge <= 0) return 0;
    const int64_t pw = int64_t(bw) / int64_t(patch);
    const int64_t ph = int64_t(bh) / int64_t(patch);
    const int64_t m = int64_t(merge);
    const int64_t nx = (pw + m - 1) / m;
    const int64_t ny = (ph + m - 1) / m;
    if (nx > INT64_MAX - 1 || ny > (INT64_MAX - 2) / (nx + 1)) return INT_MAX;
    const int64_t tot = ny * (nx + 1) + 2;
    return tot > INT_MAX ? INT_MAX : int(tot);
}

// Target (best_w, best_h) for DeepSeek-V4.1 image preprocessing (multiples of `patch`, not necessarily `patch * merge`):
// upscales below `min_pixels`, ceil-aligns to `patch`, then solves aspect-preserving shrink if tokens exceed `max_n_token`.
inline void ds41_plan_image_grid(int width, int height, int patch, int merge, int max_n_token, int64_t min_pixels,
                                 int & best_w, int & best_h) {
    constexpr int64_t kMaxDim = 65536;
    if (width <= 0 || height <= 0 || patch <= 0 || merge <= 0 || max_n_token < 4 ||
        int64_t(patch) > kMaxDim || int64_t(merge) > kMaxDim / int64_t(patch)) {
        best_w = 0;
        best_h = 0;
        return;
    }
    const int64_t p = int64_t(patch);
    const int64_t cell = p * int64_t(merge);
    const int64_t max_aligned = (kMaxDim / p) * p;
    int64_t w = width, h = height;
    if (min_pixels > 0 && w * h < min_pixels) {
        const double ratio = std::sqrt(double(min_pixels) / (double(w) * double(h)));
        w = std::clamp<int64_t>(int64_t(double(w) * ratio), 1, max_aligned);
        h = std::clamp<int64_t>(int64_t(double(h) * ratio), 1, max_aligned);
    }
    auto ceil_p = [p, max_aligned](int64_t v) -> int64_t {
        const int64_t aligned = ((std::max<int64_t>(1, v) + p - 1) / p) * p;
        return std::min(aligned, max_aligned);
    };
    int64_t bw = ceil_p(w);
    int64_t bh = ceil_p(h);
    if (ds41_image_token_count(int(bh), int(bw), patch, merge) > max_n_token) {
        const double ratio = double(h) / double(w);
        const double max_w_f = std::sqrt(double(max_n_token - 2) / ratio + 0.25) - 0.5;
        const double max_h_f = max_w_f * ratio;
        if (max_w_f < 1.0) {
            bh = std::min(max_aligned, std::max<int64_t>(1, int64_t(max_n_token - 2) / 2) * cell);
            bw = std::min(max_aligned, cell);
        } else if (max_h_f < 1.0) {
            bh = std::min(max_aligned, cell);
            bw = std::min(max_aligned, std::max<int64_t>(1, int64_t(max_n_token - 3)) * cell);
        } else {
            const double beta = std::min(std::floor(max_w_f) * double(cell) / double(w),
                                         std::floor(max_h_f) * double(cell) / double(h));
            bh = std::clamp<int64_t>(int64_t(std::floor(double(h) * beta / double(p))) * p, p, max_aligned);
            bw = std::clamp<int64_t>(int64_t(std::floor(double(w) * beta / double(p))) * p, p, max_aligned);
        }
        while (ds41_image_token_count(int(bh), int(bw), patch, merge) > max_n_token && (bw > p || bh > p)) {
            if (bw >= bh && bw > p) bw -= p;
            else if (bh > p) bh -= p;
            else break;
        }
    }
    best_w = int(bw);
    best_h = int(bh);
}

struct Ds41VisionShape {
    int embd = 0, ff = 0, patch = 0, proj = 0, merge = 3;
    int qblock = 1024;
};

struct Ds41VisionBuffers {
    size_t cols, pos, x, t, qkv, a, g, u, h, s, out;
    size_t total() const { return cols + pos + x + t + qkv + a + g + u + h + s + out; }
};

inline Ds41VisionBuffers ds41_vision_buffers(const Ds41VisionShape & v, int pw, int ph) {
    if (pw <= 0 || ph <= 0 || v.embd <= 0 || v.patch <= 0 || v.merge <= 0)
        return Ds41VisionBuffers{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const size_t N = size_t(pw) * size_t(ph);
    const size_t D = size_t(v.embd), FF = size_t(v.ff), P = size_t(v.proj);
    const size_t kk = size_t(3) * size_t(v.patch) * size_t(v.patch);
    const size_t m2 = size_t(v.merge) * size_t(v.merge);
    const size_t nx = size_t((pw + v.merge - 1) / v.merge);
    const size_t ny = size_t((ph + v.merge - 1) / v.merge);
    const size_t n_grid = nx * ny;
    const size_t n_out = ny * (nx + 1) + 2;
    Ds41VisionBuffers b;
    b.cols = N * kk * 4;
    b.pos = N * 2 * 4;
    b.x = N * D * 4;
    b.t = N * D * 4;
    b.qkv = N * 3 * D * 4;
    b.a = N * D * 4;
    // g holds ViT FFN gate [N, ff], unfolded patches [n_grid, m2*D], and aligner mm.2 output [n_grid, proj].
    b.g = std::max({N * FF, n_grid * m2 * D, n_grid * P}) * 4;
    // u holds ViT FFN up [N, ff] and aligner mm.1 hidden [n_grid, proj].
    b.u = std::max(N * FF, n_grid * P) * 4;
    // h holds BF16/FP16 GEMM operand for the widest linear projection.
    b.h = std::max({N * D, N * FF, n_grid * m2 * D, n_grid * P}) * 2;
    b.s = size_t(v.qblock) * N * 4;
    b.out = n_out * P * 4;
    return b;
}

inline size_t ds41_vision_encode_need(const Ds41VisionShape & v, int pw, int ph) {
    const Ds41VisionBuffers b = ds41_vision_buffers(v, pw, ph);
    return b.total() + 2 * b.out + kVisionMarginBytes;
}

}  // namespace tqllm
