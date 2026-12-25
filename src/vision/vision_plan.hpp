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
#include <limits>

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

// ---- NemoChonk (Mistral 5 / Pixtral) vision: grid sizing & streaming-layer device workspace budget ----

// LLM token count emitted by NemoChonk Pixtral for an aligned image of size (bw, bh):
// ny rows of (nx image tokens + [IMG_BREAK]/[IMG_END]) = ny * (nx + 1).
inline int nemochonk_image_token_count(int bh, int bw, int patch, int merge) {
    if (bh <= 0 || bw <= 0 || patch <= 0 || merge <= 0) return 0;
    const int64_t a = int64_t(patch) * int64_t(merge);
    if (a <= 0 || (bw % a) != 0 || (bh % a) != 0) return 0;
    const int64_t nx = int64_t(bw) / a;
    const int64_t ny = int64_t(bh) / a;
    if (nx > INT64_MAX - 1 || ny > INT64_MAX / (nx + 1)) return INT_MAX;
    const int64_t tot = ny * (nx + 1);
    return tot > INT_MAX ? INT_MAX : int(tot);
}

// Target (out_w, out_h) for NemoChonk Pixtral image preprocessing (multiples of patch * merge = 28):
// aspect-preserving scale down to max_side (1540), ceil-align to patch * merge, then shrink if tokens > max_n_token.
inline void nemochonk_plan_image_grid(int width, int height, int patch, int merge, int max_side,
                                      int max_n_token, int & out_w, int & out_h) {
    constexpr int64_t kMaxDim = 65536;
    if (width <= 0 || height <= 0 || patch <= 0 || merge <= 0 || max_side <= 0 ||
        int64_t(patch) > kMaxDim || int64_t(merge) > kMaxDim / int64_t(patch)) {
        out_w = 0;
        out_h = 0;
        return;
    }
    const int64_t a = int64_t(patch) * int64_t(merge);
    const int64_t max_aligned = std::max<int64_t>(a, (std::min<int64_t>(max_side, kMaxDim) / a) * a);

    double rw = double(width), rh = double(height);
    const double ratio = std::max(rw / double(max_aligned), rh / double(max_aligned));
    if (ratio > 1.0) {
        rw = std::max(1.0, std::floor(rw / ratio));
        rh = std::max(1.0, std::floor(rh / ratio));
    }
    int64_t bw = std::min(max_aligned, ((int64_t(std::ceil(rw)) + a - 1) / a) * a);
    int64_t bh = std::min(max_aligned, ((int64_t(std::ceil(rh)) + a - 1) / a) * a);
    bw = std::max(bw, a);
    bh = std::max(bh, a);

    if (max_n_token >= 2 && nemochonk_image_token_count(int(bh), int(bw), patch, merge) > max_n_token) {
        const double ar = double(height) / double(width);
        const double max_w_f = std::sqrt(double(max_n_token) / ar + 0.25) - 0.5;
        const double max_h_f = max_w_f * ar;
        if (max_w_f < 1.0) {
            bw = a;
            bh = std::min(max_aligned, std::max<int64_t>(1, int64_t(max_n_token) / 2) * a);
        } else if (max_h_f < 1.0) {
            bh = a;
            bw = std::min(max_aligned, std::max<int64_t>(1, int64_t(max_n_token) - 1) * a);
        } else {
            bw = std::clamp<int64_t>(int64_t(std::floor(max_w_f)) * a, a, max_aligned);
            bh = std::clamp<int64_t>(int64_t(std::floor(max_h_f)) * a, a, max_aligned);
        }
        while (nemochonk_image_token_count(int(bh), int(bw), patch, merge) > max_n_token && (bw > a || bh > a)) {
            if (bw >= bh && bw > a) bw -= a;
            else if (bh > a) bh -= a;
            else break;
        }
    }
    out_w = int(bw);
    out_h = int(bh);
}

struct NemoChonkVisionShape {
    int embd = 2048, ff = 6144, patch = 14, proj = 3072, merge = 2;
};

inline size_t vis_align256(size_t n) noexcept {
    constexpr size_t kMax = std::numeric_limits<size_t>::max() - 255u;
    return n > kMax ? std::numeric_limits<size_t>::max() : ((n + 255u) & ~size_t(255u));
}

// Device bytes for one streaming NemoChonk Pixtral encode (transient buffers freed when encode() returns;
// only `out` is retained for the caller): includes double-buffered 2-slot BF16/FP16 layer staging,
// FP32 residual X, and a single aliased 16-bit/FP32 activation workspace (`work`, zero global score matrix).
struct NemoChonkVisionBuffers {
    size_t layer_w = 0, small_w = 0, pos = 0, x = 0, work = 0, out = 0;
    // Internal 256B-aligned byte offsets shared with NemoChonkVision::encode_impl (not added to total()).
    size_t layer_slot_stride = 0;
    size_t work_patch_t_off = 0;
    size_t work_attn_qkv_off = 0;
    size_t work_ffn_g_off = 0;
    size_t work_ffn_u_off = 0;
    size_t work_proj_buf1_off = 0;
    size_t total() const { return layer_w + small_w + pos + x + work + out; }
};

inline constexpr int kNemoChonkVisionFfnChunk = 2048;

inline NemoChonkVisionBuffers nemochonk_vision_buffers(const NemoChonkVisionShape & v, int pw, int ph) {
    if (pw <= 0 || ph <= 0 || v.embd <= 0 || v.ff <= 0 || v.patch <= 0 || v.proj <= 0 || v.merge <= 0 ||
        pw > 65536 || ph > 65536 || v.embd > 65536 || v.ff > 262144 || v.patch > 256 || v.proj > 65536 ||
        v.merge > 16 || int64_t(pw) * int64_t(ph) > (int64_t(1) << 22))
        return NemoChonkVisionBuffers{};
    const size_t N = size_t(pw) * size_t(ph);
    const size_t D = size_t(v.embd), FF = size_t(v.ff), P = size_t(v.proj);
    const size_t kk = size_t(3) * size_t(v.patch) * size_t(v.patch);
    const size_t m2 = size_t(v.merge) * size_t(v.merge);
    const size_t nx = size_t(pw / v.merge);
    const size_t ny = size_t(ph / v.merge);
    const size_t n_grid = nx * ny;
    const size_t n_out = ny * (nx + 1);
    const size_t ffn_n = std::min<size_t>(N, size_t(kNemoChonkVisionFfnChunk));
    NemoChonkVisionBuffers b{};
    // Double-buffered (2-slot) BF16/FP16 layer staging: qkv (3*D*D) + o (D*D) + w1/w3/w2 (3*D*FF)
    const size_t vit_layer_b = (4u * D * D + 3u * D * FF) * 2u;
    const size_t proj_stage_b = std::max({D * m2 * D * 2u, P * D * 2u, P * P * 2u});
    b.layer_slot_stride = vis_align256(std::max(vit_layer_b, proj_stage_b));
    b.layer_w = 2u * b.layer_slot_stride;
    // Patch conv (FP32) + ln_pre + pre_mm + 2-slot double-buffered (attn_norm + ffn_norm) + sentinels (FP32)
    b.small_w = (D * kk + 6u * D + 2u * P) * 4u;
    b.pos = N * 2u * 4u;
    b.x = N * D * 4u;
    // Disjoint-phase aliased workspace:
    //  0) Patch conv: cols [N, kk] FP32 + T [N, D] FP32
    //  1) Attention:  T_16/A_16 [N, D] 16b + QKV_16 [N, 3*D] 16b (FlashAttention uses zero global score buffer)
    //  2) Tiled FFN:  T_16 [ffn_n, D] 16b + G_16 [ffn_n, FF] 16b + U_16 [ffn_n, FF] 16b
    //  3) Projector:  buf0 max([n_grid, m2*D] 16b, [n_grid, P] FP32) + buf1 max([n_grid, D] 16b, [n_grid, P] 16b)
    b.work_patch_t_off = vis_align256(N * kk * 4u);
    b.work_attn_qkv_off = vis_align256(N * D * 2u);
    b.work_ffn_g_off = vis_align256(ffn_n * D * 2u);
    b.work_ffn_u_off = b.work_ffn_g_off + vis_align256(ffn_n * FF * 2u);
    b.work_proj_buf1_off = vis_align256(std::max(n_grid * m2 * D * 2u, n_grid * P * 4u));
    const size_t work_patch = b.work_patch_t_off + vis_align256(N * D * 4u);
    const size_t work_attn = b.work_attn_qkv_off + vis_align256(N * 3u * D * 2u);
    const size_t work_ffn = b.work_ffn_u_off + vis_align256(ffn_n * FF * 2u);
    const size_t work_proj = b.work_proj_buf1_off + vis_align256(std::max(n_grid * D * 2u, n_grid * P * 2u));
    b.work = std::max({work_patch, work_attn, work_ffn, work_proj});
    b.out = n_out * P * 4u;
    return b;
}

inline size_t nemochonk_vision_encode_need(const NemoChonkVisionShape & v, int pw, int ph) {
    const NemoChonkVisionBuffers b = nemochonk_vision_buffers(v, pw, ph);
    return b.total() + 2 * b.out + kVisionMarginBytes;
}

// Compute extra VRAM headroom for a single vision OOM retry from the failed allocation and reported free bytes:
// covers the actual shortfall plus allocator fragmentation slack (at least `failed_bytes` and `need / 4`),
// rounded up to 16 MiB so small images do not evict a fixed 512 MiB of expert banks while large OOMs request enough.
inline size_t vision_retry_headroom(size_t need, size_t failed_bytes, size_t free_bytes) {
    constexpr size_t kAlign = size_t(16) << 20;
    const size_t shortfall = failed_bytes > free_bytes ? (failed_bytes - free_bytes) : 0u;
    const size_t half_failed = failed_bytes / 2u;
    const size_t shortfall_plus =
        (half_failed > std::numeric_limits<size_t>::max() - shortfall)
            ? std::numeric_limits<size_t>::max()
            : (shortfall + half_failed);
    const size_t base = std::max({failed_bytes, shortfall_plus, need / 4u});
    if (base == 0u) return kAlign;
    if (base > std::numeric_limits<size_t>::max() - (kAlign - 1u)) return base;
    return ((base + kAlign - 1u) / kAlign) * kAlign;
}

// Host-RAM budget for tqserve's LRU vision embedding cache, computed after the model (and HostExpertTier) loads,
// or overridden via --vision-cache-mb N (0 = off, < 0 = auto).
// In auto mode, leaves the standard host reserve (`clamp(host_total / 20, 4 GiB, 5 GiB)`) untouched and uses up to
// 5% of remaining post-load spare host RAM (capped at 512 MiB, disabled below 16 MiB).
inline size_t vision_cache_budget_bytes(size_t host_avail_after_model, size_t host_total,
                                        int64_t override_mb = -1) {
    if (override_mb == 0) return 0u;
    if (override_mb > 0) {
        const uint64_t capped_mb = std::min<uint64_t>(uint64_t(override_mb), 65536u);
        return size_t(capped_mb) << 20;
    }
    if (!host_avail_after_model) return 0u;
    constexpr size_t kMinReserve = size_t(4) << 30;
    constexpr size_t kMaxReserve = size_t(5) << 30;
    constexpr size_t kMinUseful = size_t(16) << 20;
    constexpr size_t kAutoCap = size_t(512) << 20;
    const size_t reserve = host_total ? std::clamp(host_total / 20u, kMinReserve, kMaxReserve) : kMaxReserve;
    if (host_avail_after_model <= reserve) return 0u;
    const size_t budget = (host_avail_after_model - reserve) / 20u;
    return budget < kMinUseful ? 0u : std::min(budget, kAutoCap);
}

}  // namespace tqllm
