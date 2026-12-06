// The vision encode's device bytes (src/vision/vision_plan.hpp). The server asks the engine for this much free memory
// before each image (expert banks lent when it is not free), so it must cover every buffer the encoder allocates: the
// buffer sizes are checked term by term, and the total for the Qwen3-VL tower of Qwen4-35B-A3B's mmproj at the default
// --image-max-tokens 4096 (a 3840x2160 image: 4080 tokens) against the ~1 GB measured on an RTX 3090.
#include "vision_plan.hpp"

#include <cstdio>

namespace {
using namespace tqllm;
int fails = 0;
void ok(bool pass, const char * what) {
    std::printf("%s %s\n", pass ? "PASS" : "FAIL", what);
    if (!pass) ++fails;
}
constexpr size_t MB = size_t(1) << 20;
}  // namespace

int main() {
    // clip.vision.*: embedding_length 1152, feed_forward_length 4304, patch_size 16, projection_dim 2048, merge 2
    const VisionShape q{1152, 4304, 16, 2048, 2, 1024};
    const int tokens = 4080, N = tokens * 4;  // 3840x2160 at 4096 tokens: 68 x 60 merged tokens, 136 x 120 patches
    const auto b = vision_buffers(q, N);
    ok(b.cols == size_t(N) * 768 * 4, "im2col: 3 x 16 x 16 FP32 per patch");
    ok(b.x == size_t(N) * 1152 * 4 && b.t == b.x && b.a == b.x, "residual, scratch and attention output: one FP32 row per patch");
    ok(b.qkv == 3 * b.x, "qkv: three rows per patch");
    ok(b.f == size_t(N) * 4304 * 4, "ffn: the wider of ff and the hidden size");
    ok(b.h == size_t(N) * 4608 * 2, "FP16 GEMM input: the widest operand, the merger's 4 x 1152");
    ok(b.s == size_t(1024) * N * 4, "attention scores: one query block against every patch");
    ok(b.out == size_t(tokens) * 2048 * 4, "output: one projection row per merged token");
    ok(b.total() == b.cols + b.pos + b.x + b.t + b.qkv + b.a + b.f + b.h + b.s + b.out, "total is the sum of the buffers");
    std::printf("4080-token image: buffers %zu MB, need %zu MB\n", b.total() / MB, vision_encode_need(q, N) / MB);
    ok(b.total() > 950 * MB && b.total() < 1050 * MB, "4080 tokens: ~1 GB of buffers (cudaMalloc failed with ~300 MB free)");
    ok(vision_encode_need(q, N) == b.total() + 2 * b.out + kVisionMarginBytes, "need: buffers, the old output and the embedding copy, margin");
    // more patches never need less, and an empty image needs only the margin
    size_t last = 0;
    bool grows = true;
    for (int n = 4; n <= 4 * 4096; n += 4 * 97) { grows = grows && vision_encode_need(q, n) >= last; last = vision_encode_need(q, n); }
    ok(grows, "need grows with the patch count");
    ok(vision_encode_need(q, 0) == kVisionMarginBytes && vision_encode_need(q, -4) == kVisionMarginBytes, "no patches: the margin only");
    // a small tower (hidden wider than ff): the ffn buffer still holds a hidden row, the FP16 input the merger's 4 rows
    const VisionShape s{1024, 512, 14, 896, 2, 1024};
    const auto c = vision_buffers(s, 64);
    ok(c.f == size_t(64) * 1024 * 4 && c.h == size_t(64) * 4096 * 2, "ff below the hidden size: hidden-wide buffers");
    if (fails) std::printf("vision_plan: %d FAILED\n", fails);
    return fails ? 1 : 0;
}
