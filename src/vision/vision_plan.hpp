#pragma once
// Device bytes of one image encode (Qwen3-VL ViT + 2x2 merger, vision.cpp), CUDA-free so tests/vision_plan.cpp checks it.
// The encoder allocates its per-image buffers from these sizes, and the server asks the engine for this much free memory
// before the encode (Model::lend_device_memory): a card full of expert banks and a long conversation's K/V had ~300 MB
// free, and a 4096-token image's buffers (~1 GB) failed to allocate (HTTP 500 "vision: out of memory").
#include <algorithm>
#include <cstddef>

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

}  // namespace tqllm
