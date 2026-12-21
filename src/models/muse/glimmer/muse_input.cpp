// Multimodal prompt-image input for MuseEngine (chunked-prefill span slicing + FP32 -> BF16 injection).
#include "muse_engine.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tqllm {
namespace muse_detail {

void MuseEngine::set_prompt_images(const std::vector<PromptImage> & images) {
    sl().mm_pending.clear();
    if (images.empty()) {
        return;
    }
    const size_t H = size_t(hp.n_embd);
    if (H == 0) {
        throw std::runtime_error("muse: invalid hidden size for prompt images");
    }

    struct SpanCheck {
        uint64_t beg = 0;
        uint64_t end = 0;
    };
    std::vector<SpanCheck> spans;
    spans.reserve(images.size());

    size_t total_rows = 0;
    for (const auto & im : images) {
        if (im.nx <= 0 || im.ny <= 0) {
            throw std::invalid_argument("muse: prompt image has non-positive grid extent");
        }
        if (!im.emb) {
            throw std::invalid_argument("muse: prompt image missing device embedding pointer");
        }
        const uint64_t nt = uint64_t(im.nx) * uint64_t(im.ny);
        if (nt > std::numeric_limits<size_t>::max() - total_rows ||
            uint64_t(im.at) > uint64_t(context_) ||
            nt > uint64_t(context_) - uint64_t(im.at)) {
            throw std::invalid_argument("muse: prompt image span exceeds context");
        }
        spans.push_back({uint64_t(im.at), uint64_t(im.at) + nt});
        total_rows += size_t(nt);
    }

    std::sort(spans.begin(), spans.end(), [](const SpanCheck & a, const SpanCheck & b) {
        return a.beg < b.beg || (a.beg == b.beg && a.end < b.end);
    });
    for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].beg < spans[i - 1].end) {
            throw std::invalid_argument("muse: overlapping prompt image spans");
        }
    }

    if (total_rows > std::numeric_limits<size_t>::max() / (H * sizeof(bf16))) {
        throw std::runtime_error("muse: prompt image buffer size overflow");
    }
    ScopedRank sr0(*this, 0);
    if (total_rows > mm_img_rows_) {
        mm_img_ = Buf(total_rows * H * sizeof(bf16));
        mm_img_rows_ = total_rows;
    }

    std::vector<PendingImage> pending;
    pending.reserve(images.size());
    size_t r0 = 0;
    for (const auto & im : images) {
        const size_t nt = size_t(im.nx) * size_t(im.ny);
        tqllm_cuda::f32_to_bf16(im.emb, mm_img_.as<bf16>() + r0 * H, int64_t(nt) * int64_t(H), cur().stream);
        pending.push_back({im.at, uint32_t(im.nx), uint32_t(im.ny), r0, im.key});
        r0 += nt;
    }
    ck(cudaStreamSynchronize(cur().stream));
    host_stage_busy_ = false;
    sl().mm_pending = std::move(pending);
}

void MuseEngine::set_continuation(int phase) {
    continuation_ = phase;
    if (phase == 0) {
        for (auto & st : slot_) {
            if (st.gen.done) {
                st.held_seq.clear();
                st.held_plen = 0;
                st.cont_committed = 0;
            }
        }
    }
}

uint32_t MuseEngine::prefix_reuse(int s, const std::vector<uint32_t> & p,
                                  const std::vector<PromptImage> & images) const {
    if (s < 0 || s >= slots_ || !images.empty() || !sl(s).mm_pending.empty()) {
        return 0u;
    }
    return prefix_reuse(s, p);
}

bool MuseEngine::share_kept(const std::vector<uint32_t> & p, const std::vector<PromptImage> & images) {
    if (!images.empty() || swa_ring_ > 0 || !sl().mm_pending.empty()) {
        return false;
    }
    return Engine::share_kept(p, images);
}

bool MuseEngine::has_active_images_in_range(uint32_t pos, int n) const {
    if (n <= 0 || sl().mm_pending.empty()) {
        return false;
    }
    const uint64_t beg = pos;
    const uint64_t end = beg + uint64_t(n);
    for (const auto & im : sl().mm_pending) {
        const uint64_t im_beg = im.at;
        const uint64_t im_end = im_beg + uint64_t(im.nx) * uint64_t(im.ny);
        if (beg < im_end && im_beg < end) {
            return true;
        }
    }
    return false;
}

void MuseEngine::apply_chunk_images(uint32_t pos, int n, bf16 * x) {
    if (n <= 0 || sl().mm_pending.empty() || !mm_img_.p || !x) {
        return;
    }
    const uint64_t chunk_beg = pos;
    const uint64_t chunk_end = chunk_beg + uint64_t(n);
    const size_t H = size_t(hp.n_embd);
    for (const auto & im : sl().mm_pending) {
        const uint64_t im_beg = im.at;
        const uint64_t im_end = im_beg + uint64_t(im.nx) * uint64_t(im.ny);
        const uint64_t ov_beg = std::max(chunk_beg, im_beg);
        const uint64_t ov_end = std::min(chunk_end, im_end);
        if (ov_beg >= ov_end) {
            continue;
        }
        const size_t dst_row = size_t(ov_beg - chunk_beg);
        const size_t src_row = im.row0 + size_t(ov_beg - im_beg);
        const size_t copy_rows = size_t(ov_end - ov_beg);
        ck(cudaMemcpyAsync(x + dst_row * H, mm_img_.as<bf16>() + src_row * H,
                           copy_rows * H * sizeof(bf16), cudaMemcpyDeviceToDevice, cur().stream));
    }
}

}  // namespace muse_detail
}  // namespace tqllm
