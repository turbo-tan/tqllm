// Prefill inputs: image embeddings and normalised / rotated FP16 matrix input.
#include "qwen35_engine.hpp"

namespace tqllm {
namespace qwen35_detail {

void Qwen35Engine::set_prompt_images(const std::vector<PromptImage> & ims) {
    mm_pending.clear();
    if (ims.empty()) return;
    if (!cfg.msec[0]) throw std::runtime_error("model has no M-RoPE sections (rope.dimension_sections): no image input");
    const int H = int(cfg.hidden);
    size_t rows = 0;
    bool any_emb = false;
    for (const auto & im : ims) {
        rows += size_t(im.nx) * size_t(im.ny);
        any_emb = any_emb || im.emb != nullptr;
    }
    // Split followers receive just the geometry, but still need the table for M-RoPE on their own layers.
    if (any_emb && rows > mm_img_rows) {
        mm_img = Buf(rows * size_t(H) * 2);
        mm_img_rows = rows;
    }
    if (!mm_tab.p) mm_tab = Buf(size_t(NBUF) * 4 * sizeof(int));
    std::vector<PendingImage> pending;
    pending.reserve(ims.size());
    size_t r0 = 0;
    for (const auto & im : ims) {
        const size_t nt = size_t(im.nx) * size_t(im.ny);
        if (im.emb) tqllm_cuda::f32_to_bf16(im.emb, mm_img.as<bf16>() + r0 * size_t(H), int64_t(nt) * H, stream);
        pending.push_back({im.at, im.nx, im.ny, r0, im.key});
        r0 += nt;
    }
    sync_ck();
    mm_pending = std::move(pending);
}

void Qwen35Engine::nrot_h(const bf16 * x, const float * w, const float * partial, __half * xh, int k, int n) {
    switch (basis_) {
        case Basis::Tq4Rot128: tqllm_cuda::tq4_norm_rotate_h(x, w, partial, cfg.eps, xh, k, n, stream); break;
        case Basis::Tq3Rot32: tqllm_cuda::norm_rotate_h(x, w, partial, cfg.eps, xh, k, n, stream); break;
        case Basis::Plain: tqllm_cuda::norm_h(x, w, partial, cfg.eps, xh, k, n, stream); break;
    }
}

void Qwen35Engine::prep_input(Basis b, const bf16 * x, __half * xh, int k, int n) {
    switch (b) {
        case Basis::Tq4Rot128: tqllm_cuda::tq4_rotate_h(x, xh, k, n, stream); break;
        case Basis::Tq3Rot32: tqllm_cuda::tq3_rotate_h(x, xh, k, n, stream); break;
        case Basis::Plain: tqllm_cuda::bf16_to_h(x, xh, int64_t(n) * k, stream); break;
    }
}

}  // namespace qwen35_detail
}  // namespace tqllm
