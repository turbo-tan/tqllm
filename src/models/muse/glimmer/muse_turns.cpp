// Follow-up turns for MuseEngine (--prompt-cache on). The sliding-window layers and the drafter keep only a ring of recent
// positions, so an answer longer than the ring's slack overwrites the end of the prompt. Just before that happens the ring
// is copied to host memory once; a short answer copies nothing.
#include "muse_engine.hpp"
#include "muse_continuation.hpp"

#include <cstdio>

namespace tqllm {
namespace muse_detail {

HostWindow::~HostWindow() {
    if (p) (void) cudaFreeHost(p);
}

bool HostWindow::reserve(size_t bytes) {
    if (n >= bytes) return true;
    if (p) (void) cudaFreeHost(std::exchange(p, nullptr));
    n = 0;
    void * q = nullptr;
    if (cudaMallocHost(&q, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    p = static_cast<char *>(q);
    n = bytes;
    return true;
}

void MuseEngine::set_prompt_cache(bool on) { prompt_cache_ = on; }

MuseRingState MuseEngine::model_ring(const SlotState & st) const {
    return {swa_ring_, int(hp.n_swa), st.model_window.saved_at, st.model_window.floor, st.model_window.saved_floor};
}
MuseRingState MuseEngine::drafter_ring(const SlotState & st) const {
    if (!drafter_) return {};
    return {drafter_->ring(), drafter_->window(), st.drafter_window.saved_at, st.drafter_window.floor, st.drafter_window.saved_floor};
}

MuseTurnReuse MuseEngine::turn_reuse(const SlotState & st, const std::vector<uint32_t> & prompt) const {
    if (!prompt_cache_ || !st.mm_pending.empty()) return {};
    return muse_turn_reuse(st.cached, prompt, st.turn_end, model_ring(st), drafter_ring(st), uint32_t(kMaxVerifyN));
}

void MuseEngine::begin_turn(SlotState & st, uint32_t prompt_len) {
    st.turn_end = prompt_len;
    st.model_window.saved_at = st.drafter_window.saved_at = 0;
}

void MuseEngine::shorten_kept(SlotState & st, uint32_t keep, const MuseTurnReuse & plan) {
    const uint32_t kept = uint32_t(st.cached.size()), spill = uint32_t(kMaxVerifyN);
    if (keep > 0 && keep >= kept && !plan.restore_model && !plan.restore_drafter) return;
    st.model_window.floor = muse_floor_after(model_ring(st), plan.restore_model, keep, kept, spill);
    st.drafter_window.floor = muse_floor_after(drafter_ring(st), plan.restore_drafter, keep, kept, spill);
    st.cached.resize(keep);
}

// Each plane is copied on the stream that writes it, so the copy sees the state before the next step without a wait.
void MuseEngine::copy_model_window(SlotState & st, bool to_host) {
    size_t at = 0;
    auto plane = [&](void * dev, size_t bytes) {
        if (!dev || !bytes) return;
        char * h = st.model_window.p + at;
        at += bytes;
        ck(to_host ? cudaMemcpyAsync(h, dev, bytes, cudaMemcpyDeviceToHost, cur().stream)
                   : cudaMemcpyAsync(dev, h, bytes, cudaMemcpyHostToDevice, cur().stream));
    };
    for_each_ring_plane(st, plane);
}

template <class Fn> void MuseEngine::for_each_ring_plane(SlotState & st, Fn && fn) {
    const size_t row = size_t(hp.kv_dim()) * sizeof(bf16);
    for (int r = 0; r < int(devs_.size()); ++r) {
        ScopedRank sr(*this, r);
        for (uint32_t l = 0; l < hp.n_layer; ++l) {
            if (!hp.is_swa(l)) continue;
            if (tp_mode_) {
                DevCtx & D = cur();
                for (std::vector<Buf> * v : {&D.tp_kc, &D.tp_vc, &D.tp_kc_s, &D.tp_vc_s})
                    if (l < v->size()) fn((*v)[l].p, (*v)[l].bytes);
            } else if (layer_rank_[l] == r) {
                fn(st.kc[l].p, size_t(swa_ring_) * row);
                fn(st.vc[l].p, size_t(swa_ring_) * row);
            }
        }
    }
}

void MuseEngine::keep_turn_end(int slot, uint32_t written, uint32_t next) {
    SlotState & st = slot_[size_t(slot)];
    if (!prompt_cache_ || st.turn_end == 0) return;
    auto no_memory = [&](size_t bytes) {
        std::fprintf(stderr, "muse: prompt cache: no host memory for %.0f MiB; the next turn reads the whole chat\n", double(bytes) / 1048576.0);
        st.turn_end = 0;
    };
    if (muse_ring_copy_due(st.turn_end, next, model_ring(st), uint32_t(kMaxVerifyN))) {
        size_t bytes = 0;
        for_each_ring_plane(st, [&](void * p, size_t n) { if (p) bytes += n; });
        if (!st.model_window.reserve(bytes)) return no_memory(bytes);
        copy_model_window(st, true);
        st.model_window.saved_at = written;
        st.model_window.saved_floor = st.model_window.floor;
    }
    if (drafter_ && muse_ring_copy_due(st.turn_end, next, drafter_ring(st), uint32_t(kMaxVerifyN))) {
        ScopedRank sr(*this, drafter_rank());
        drafter_->select_sequence(slot);
        const size_t bytes = drafter_->window_bytes();
        if (!st.drafter_window.reserve(bytes)) return no_memory(bytes);
        drafter_->copy_window(st.drafter_window.p, true);
        st.drafter_window.saved_at = written;
        st.drafter_window.saved_floor = st.drafter_window.floor;
        drafter_->select_sequence(cur_slot_);
    }
}

void MuseEngine::return_to_turn_end(int slot, const MuseTurnReuse & plan) {
    SlotState & st = slot_[size_t(slot)];
    if (plan.restore_model) copy_model_window(st, false);
    if (plan.restore_drafter) {
        ScopedRank sr(*this, drafter_rank());
        drafter_->select_sequence(slot);
        drafter_->copy_window(st.drafter_window.p, false);
        drafter_->select_sequence(cur_slot_);
    }
}

}  // namespace muse_detail
}  // namespace tqllm
