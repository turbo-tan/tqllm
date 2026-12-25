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

    // DeepSeek-V4.1 vision grid planner and buffer sizing (deepseek41v: patch=14, merge=3, max_tok=1024, min_px=295936)
    ok(ds41_round_half_even(0.5) == 0 && ds41_round_half_even(1.5) == 2 &&
       ds41_round_half_even(2.5) == 2 && ds41_round_half_even(3.5) == 4 &&
       ds41_round_half_even(2.4) == 2 && ds41_round_half_even(2.6) == 3,
       "ds41 half-to-even rounding matches Python round()");
    ok(ds41_image_token_count(672, 672, 14, 3) == 274 &&
       ds41_image_token_count(13 * 42, 2 * 42, 14, 3) == 41,
       "ds41 token count: [start] + ny*(nx + newline) + [end]");
    int bw = 0, bh = 0;
    ds41_plan_image_grid(672, 672, 14, 3, 1024, 295936, bw, bh);
    ok(bw == 672 && bh == 672 && ds41_image_token_count(bh, bw, 14, 3) == 274,
       "ds41 672x672 grid: 48x48 patches, 16x16 merged, 274 tokens");
    ds41_plan_image_grid(100, 100, 14, 3, 1024, 295936, bw, bh);
    ok(bw == bh && int64_t(bw) * bh >= 295936 && (bw % 14) == 0 && (bh % 14) == 0 &&
       ds41_image_token_count(bh, bw, 14, 3) <= 1024,
       "ds41 small image upscales to min_pixels within max_tokens");
    ds41_plan_image_grid(4000, 3000, 14, 3, 1024, 295936, bw, bh);
    const int big_tok = ds41_image_token_count(bh, bw, 14, 3);
    ok(big_tok <= 1024 && big_tok > 800 && (bw % 14) == 0 && (bh % 14) == 0 && bw <= 4000 && bh <= 3000,
       "ds41 large 4000x3000 image downscales cleanly under 1024 tokens");
    ds41_plan_image_grid(4000, 100, 14, 3, 1024, 295936, bw, bh);
    ok(bw >= 14 && bh >= 14 && bw > bh && ds41_image_token_count(bh, bw, 14, 3) <= 1024,
       "ds41 extreme aspect ratio stays valid within max_tokens");
    ds41_plan_image_grid(700, 700, 14, 3, 1024, 295936, bw, bh);
    ok(bw == 700 && bh == 700 && ds41_image_token_count(bh, bw, 14, 3) == 308,
       "ds41 non-multiple-of-3 patches ceil-divide into 17x17 merged tokens");
    const Ds41VisionShape ds_sh{1024, 2816, 14, 5120, 3, 1024};
    const auto ds_b = ds41_vision_buffers(ds_sh, 96, 93);
    ok(ds_b.total() == ds_b.cols + ds_b.pos + ds_b.x + ds_b.t + ds_b.qkv + ds_b.a + ds_b.g + ds_b.u +
                       ds_b.h + ds_b.s + ds_b.out,
       "ds41 buffer total is the sum of all device buffers");
    ok(ds41_vision_encode_need(ds_sh, 96, 93) == ds_b.total() + 2 * ds_b.out + kVisionMarginBytes,
       "ds41 need includes buffers, output copies, and margin");
    ok(ds41_vision_encode_need(ds_sh, 0, 0) == kVisionMarginBytes, "ds41 empty image needs only the margin");
    ok(ds41_vision_encode_need(ds_sh, 96, 93) >= ds41_vision_encode_need(ds_sh, 48, 48),
       "ds41 need grows monotonically with patch grid");
    // Large dimensions / extreme aspect ratios stay overflow-safe in int64 arithmetic.
    ds41_plan_image_grid(60000, 60000, 14, 3, 1024, 295936, bw, bh);
    ok(bw >= 14 && bh >= 14 && ds41_image_token_count(bh, bw, 14, 3) <= 1024,
       "ds41 60000x60000 image plans safely without 32-bit pixel overflow");

    // NemoChonk (Pixtral ViT + 2x2 PatchMerger + [IMG_BREAK]/[IMG_END]): patch=14, merge=2, align=28, max_image_size=1540
    ok(nemochonk_image_token_count(1540, 1540, 14, 2) == 55 * 56,
       "nemochonk 1540x1540 token count: ny*(nx + 1) = 55 * 56 = 3080");
    ok(nemochonk_image_token_count(28, 56, 14, 2) == 1 * 3,
       "nemochonk 28x56 token count: 1*(2 + 1) = 3");
    nemochonk_plan_image_grid(1540, 1540, 14, 2, 1540, 3080, bw, bh);
    ok(bw == 1540 && bh == 1540, "nemochonk 1540x1540 keeps exact aligned size");
    nemochonk_plan_image_grid(3080, 1540, 14, 2, 1540, 3080, bw, bh);
    ok(bw == 1540 && bh == 784 && (bw % 28) == 0 && (bh % 28) == 0 &&
       nemochonk_image_token_count(bh, bw, 14, 2) <= 3080,
       "nemochonk 3080x1540 downscales aspect-preserving to max_image_size=1540 and aligns to 28");
    nemochonk_plan_image_grid(100, 100, 14, 2, 1540, 3080, bw, bh);
    ok(bw == 112 && bh == 112, "nemochonk 100x100 rounds up to multiple of 28 without upscaling to 1540");
    nemochonk_plan_image_grid(1540, 1540, 14, 2, 1540, 256, bw, bh);
    ok((bw % 28) == 0 && (bh % 28) == 0 && nemochonk_image_token_count(bh, bw, 14, 2) <= 256 &&
       nemochonk_image_token_count(bh, bw, 14, 2) > 180,
       "nemochonk max_tokens cap shrinks grid cleanly");
    nemochonk_plan_image_grid(60000, 60000, 14, 2, 1540, 3080, bw, bh);
    ok(bw >= 28 && bh >= 28 && bw <= 1540 && bh <= 1540 && nemochonk_image_token_count(bh, bw, 14, 2) <= 3080,
       "nemochonk 60000x60000 image plans safely without overflow");
    const NemoChonkVisionShape nc_sh{2048, 6144, 14, 3072, 2};
    const auto nc_b = nemochonk_vision_buffers(nc_sh, 52, 52);  // 728x728
    ok(nc_b.total() == nc_b.layer_w + nc_b.small_w + nc_b.pos + nc_b.x + nc_b.work + nc_b.out,
       "nemochonk buffer total is the sum of all transient device buffers");
    ok(nc_b.layer_w == 218103808u && nc_b.layer_slot_stride == 109051904u && nc_b.work == 58720256u,
       "nemochonk 728x728 exact double-buffered layer_w and aliased work sizes");
    ok(nemochonk_vision_encode_need(nc_sh, 52, 52) == nc_b.total() + 2 * nc_b.out + kVisionMarginBytes,
       "nemochonk need includes streaming layer buffer, scratch, output copies, and margin");
    ok(nemochonk_vision_encode_need(nc_sh, 0, 0) == kVisionMarginBytes, "nemochonk empty image needs only margin");
    ok(nemochonk_vision_encode_need(nc_sh, 110, 110) >= nemochonk_vision_encode_need(nc_sh, 52, 52),
       "nemochonk need grows monotonically with patch grid");
    const NemoChonkVisionShape nc_422b{2048, 6144, 14, 5632, 2};
    const auto nc_1540 = nemochonk_vision_buffers(nc_422b, 110, 110);  // max 1540x1540 (N=12100, 3080 tokens)
    const auto nc_chart = nemochonk_vision_buffers(nc_422b, 104, 72);  // 1908 rows (N=7488)
    ok(nc_1540.work == 198246400u && nc_1540.total() < 600 * MB,
       "nemochonk 422B 1540x1540 transient VRAM stays under 600 MiB");
    ok(nc_chart.total() < 550 * MB && nemochonk_vision_encode_need(nc_422b, 104, 72) < 700 * MB,
       "nemochonk 422B 1908-token image stays under 700 MiB (fits inside 768 MiB keep_free)");
    // Edge shapes: proj > D dominating layer_w/work_proj, N < 2048 vs N > 2048, ny == 1, invalid overflow dims
    const NemoChonkVisionShape nc_wide_proj{128, 256, 2, 1024, 2};
    const auto nc_wp = nemochonk_vision_buffers(nc_wide_proj, 4, 2);
    ok(nc_wp.layer_slot_stride == vis_align256(1024u * 1024u * 2u) &&
           nc_wp.work_proj_buf1_off == vis_align256(2u * 1024u * 4u) && nc_wp.out == 3u * 1024u * 4u,
       "nemochonk planner handles proj > D and ny == 1 cleanly");
    const auto nc_ovf = nemochonk_vision_buffers({1 << 29, 4, 1, 4, 4}, 4, 4);
    ok(nc_ovf.total() == 0u, "nemochonk planner rejects out-of-range dimensions without wrapping");

    // Host-RAM vision cache auto sizing + explicit override (#265.1)
    constexpr size_t GB = size_t(1) << 30;
    ok(vision_cache_budget_bytes(40 * GB, 128 * GB) == 512 * MB,
       "vision cache auto caps at 512 MiB when plenty of spare RAM remains");
    ok(vision_cache_budget_bytes(9 * GB, 64 * GB) == 256 * MB,
       "vision cache auto scales to 5% of spare RAM above 4-5 GiB reserve");
    ok(vision_cache_budget_bytes(4 * GB + 200 * MB, 32 * GB) == 0,
       "vision cache auto disables cleanly when 5% of spare RAM is below 16 MiB");
    ok(vision_cache_budget_bytes(3 * GB, 32 * GB) == 0 && vision_cache_budget_bytes(0, 64 * GB) == 0,
       "vision cache auto returns 0 at or below host RAM reserve");
    ok(vision_cache_budget_bytes(100 * GB, 128 * GB, 0) == 0,
       "vision cache explicit override=0 disables caching regardless of free RAM");
    ok(vision_cache_budget_bytes(1 * GB, 16 * GB, 128) == 128 * MB,
       "vision cache explicit override > 0 honors requested MiB");
    ok(vision_cache_budget_bytes(1 * GB, 16 * GB, 999999) == size_t(65536) * MB,
       "vision cache explicit override clamps cleanly at 65536 MiB");

    // Dynamic OOM retry headroom (#265.1)
    {
        const size_t frag = vision_retry_headroom(128 * MB, 256 * 1024, 64 * MB);
        ok(frag >= 32 * MB && frag <= 128 * MB && (frag % (16 * MB)) == 0,
           "vision retry headroom on fragmented OOM is positive, bounded, and 16 MiB aligned");
        const size_t shortf = vision_retry_headroom(200 * MB, 300 * MB, 50 * MB);
        ok(shortf >= 300 * MB && (shortf % (16 * MB)) == 0,
           "vision retry headroom covers exact shortfall plus fragmentation slack");
        const size_t large = vision_retry_headroom(1024 * MB, 0, 0);
        ok(large == 256 * MB,
           "vision retry headroom scales with encode need rather than fixed 512 MiB");
        const size_t tiny = vision_retry_headroom(0, 0, 0);
        ok(tiny == 16 * MB, "vision retry headroom floors safely at 16 MiB on zero inputs");
    }

    if (fails) std::printf("vision_plan: %d FAILED\n", fails);
    return fails ? 1 : 0;
}
