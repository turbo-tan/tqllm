// qwen35 engine: prompt park and conversation-state transfer. The class is declared in qwen35_engine.hpp.
#include "qwen35_engine.hpp"
#include "device_free.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace tqllm {
namespace qwen35_detail {

void Qwen35Engine::park_init(int slots) {
    if (!pc_on || slots < 1 || opt.prompt_park == 0) return;  // one slot too: clients taking turns keep their conversations
    // staged K/V has no flat copy on the card: old positions share the staging buffers, and past the window nothing is mapped
    if (kv_staged) return;
    // spaces are sized for a typical kept conversation (half the slot's context; each space's buffer is allocated to
    // fit when it is used): sized for the full context, 16 agents of 17K tokens got 13 spaces on a GB10 and 3 lost theirs
    const uint32_t typical = std::max<uint32_t>(context_ / 2, 1);
    size_t per = size_t(typical) * size_t(kv_row_bytes(true) + kv_row_bytes(false));  // one conversation's KV, this rank
    per = per * size_t(std::count_if(key_cache.begin(), key_cache.end(), [](const KvRef & k) { return k.p != nullptr; }));
    per += (conv_state.size() / NSLOT) * (conv_bytes() + rec_bytes());
    per += 2 * dfl_park_bytes(typical) * dfl_kc.size();
    int n = opt.prompt_park;
    if (n < 0) {
        const size_t host = tqllm::host_ram_bytes();  // physical RAM capped by the container limit (portable: no sysconf)
        int dev = 0, integrated = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev);
        const size_t budget = integrated ? host / 4 : std::min(host / 4, size_t(16) << 30);
        n = int(std::min<size_t>(size_t(4) * size_t(slots), per ? budget / per : 0));
    }
    if (n <= 0) return;
    park_ = make_state_store("local", StateStoreOptions{n});
    std::fprintf(stderr, "tqllm: prompt park: %d kept conversations outside the slots (up to %.2f GB host memory)\n", n,
                 double(per) * n / 1e9);
}

uint32_t Qwen35Engine::park_best(const std::vector<uint32_t> & prompt, const std::vector<ImageSpanKey> & cur_imgs, uint64_t * conv) const {
    uint32_t best = 0;
    if (conv) *conv = 0;
    if (!park_) return 0;
    const std::string tag = lora_layout();
    park_->for_each([&](const StateMeta & m) {
        if (lora_n && (m.layout.size() < tag.size() || m.layout.compare(m.layout.size() - tag.size(), tag.size(), tag) != 0))
            return;  // built with other LoRA scales
        const uint32_t n = pc_shared(m.tokens, m.images, false, m.positions, prompt, cur_imgs);
        if (n > best) { best = n; if (conv) *conv = m.conv; }
    });
    return best;
}

size_t Qwen35Engine::kept_kv_bytes(uint32_t snap) const {
    const size_t kr = size_t(kv_row_bytes(true)) * snap, vr = size_t(kv_row_bytes(false)) * snap;
    size_t need = 2 * dfl_park_bytes(snap) * dfl_kc.size();
    for (const auto & k : key_cache) need += k.p ? kr + vr : 0;
    return need;
}

std::string Qwen35Engine::state_layout(uint32_t snap) const {
    std::error_code ec; const auto bytes = std::filesystem::file_size(model_path_, ec);
    const size_t attn = size_t(std::count_if(key_cache.begin(), key_cache.end(), [](const KvRef & k) { return k.p != nullptr; }));
    const size_t nl = conv_state.size() / NSLOT;
    return "fmt=q35state1|engine=qwen35|model=" + std::filesystem::path(model_path_).filename().string() + ":" + (ec ? std::string("?") : std::to_string(bytes)) +
           "|rank=" + std::to_string(tp_ ? tp_->rank() : 0) + "/" + std::to_string(tp_ ? tp_->world() : 1) +
           "|layers=" + std::to_string(lr_.lo) + ".." + std::to_string(lr_.hi) + "/" + std::to_string(cfg.layers) +
           "|kv=" + std::to_string(attn) + "x(k " + std::to_string(kv_row_bytes(true)) + " + v " + std::to_string(kv_row_bytes(false)) + ")[" + std::to_string(snap) + "]" +
           "|drafter=" + std::to_string(dfl_kc.size()) + "x2x" + std::to_string(dfl_park_bytes(snap)) +
           "|recurrent=" + std::to_string(nl) + "x(" + std::to_string(conv_bytes()) + " + " + std::to_string(rec_bytes()) + ")" +
           lora_layout();
}

// runtime LoRA: a kept state is only valid under the scales it was built with (the active slot's)
std::string Qwen35Engine::lora_layout() const {
    if (!lora_n) return {};
    std::string t = "|lora=";
    for (float v : lora_slot[size_t(active)]) t += std::to_string(v) + ",";
    return t;
}

std::unique_ptr<StateBlob> Qwen35Engine::kept_blob(bool move_state, bool sys) {
    const uint32_t pc_snap = sys ? this->pc_sys : this->pc_snap;  // the positions this blob keeps
    auto & pc_host = sys ? pc_sys_host : this->pc_host;
    if (!pc_conv || !pc_snap || !pc_host || pc_seq.size() < pc_snap) return nullptr;
    const size_t kr = size_t(kv_row_bytes(true)) * pc_snap, vr = size_t(kv_row_bytes(false)) * pc_snap;
    const size_t db = dfl_park_bytes(pc_snap), need = kept_kv_bytes(pc_snap);
    // a pooled buffer of a dropped state (smallest that fits), else a new one (the pool keeps no more buffers than states)
    auto & pool = *park_pool_;
    size_t pick = pool.size();
    for (size_t i = 0; i < pool.size(); ++i) if (pool[i].cap >= need && (pick == pool.size() || pool[i].cap < pool[pick].cap)) pick = i;
    ParkBuf kb;
    if (pick < pool.size()) { kb = std::move(pool[pick]); pool.erase(pool.begin() + long(pick)); }
    else { if (!pool.empty()) pool.erase(pool.begin()); kb = {need, std::make_unique<HostBuf>(need)}; }
    auto * h = static_cast<char *>(kb.buf->p);
    for (size_t a = 0; a < key_cache.size(); ++a) {
        if (!key_cache[a].p) continue;
        ck(cudaMemcpyAsync(h, key_cache[a].p, kr, cudaMemcpyDeviceToHost, stream)), h += kr;
        ck(cudaMemcpyAsync(h, value_cache[a].p, vr, cudaMemcpyDeviceToHost, stream)), h += vr;
    }
    for (size_t l = 0; db && l < dfl_kc.size(); ++l) {  // the drafter's cache, so a resumed conversation drafts as before
        ck(cudaMemcpyAsync(h, dfl_kc[l].p, db, cudaMemcpyDeviceToHost, stream)), h += db;
        ck(cudaMemcpyAsync(h, dfl_vc[l].p, db, cudaMemcpyDeviceToHost, stream)), h += db;
    }
    sync_ck();
    auto b = std::make_unique<StateBlob>();
    b->meta.conv = pc_conv; b->meta.positions = pc_snap;
    b->meta.tokens.assign(pc_seq.begin(), pc_seq.begin() + pc_snap); b->meta.images = tqllm::clip_image_spans(pc_imgs, pc_snap);
    b->meta.layout = state_layout(pc_snap);
    StatePart kv; kv.kind = StatePart::Kind::KvRows; kv.bytes = need;
    void * kp = kb.buf->p;
    kv.data = std::shared_ptr<void>(kp, ParkOwn{kb.buf.release(), kb.cap, park_pool_});
    StatePart st; st.kind = StatePart::Kind::Recurrent;  // the recurrent state at snap (pc_copy's layout)
    st.bytes = (conv_state.size() / NSLOT) * (conv_bytes() + rec_bytes());
    HostBuf * state = nullptr;
    if (move_state) state = pc_host.release();
    else { state = new HostBuf(st.bytes); std::memcpy(state->p, pc_host->p, st.bytes); }
    void * sp = state->p;
    st.data = std::shared_ptr<void>(sp, ParkOwn{state, 0, nullptr});
    b->parts.push_back(std::move(kv)); b->parts.push_back(std::move(st));
    return b;
}

void Qwen35Engine::restore_kept(StateBlob & b, bool take_state) {
    const uint32_t snap = b.meta.positions;
    const size_t kr = size_t(kv_row_bytes(true)) * snap, vr = size_t(kv_row_bytes(false)) * snap;
    const auto * h = static_cast<const char *>(b.parts[0].data.get());
    if (pend_k) set_pending(0);
    if (kv_cmp) cmp_reset();  // the stand-ins belong to the conversation that leaves
    qsa.plan.unkeyed(0);  // token keys are not parked: the resumed rows stay dense
    for (size_t a = 0; a < key_cache.size(); ++a) {
        if (!key_cache[a].p) continue;
        ck(cudaMemcpyAsync(key_cache[a].p, h, kr, cudaMemcpyHostToDevice, stream)), h += kr;
        ck(cudaMemcpyAsync(value_cache[a].p, h, vr, cudaMemcpyHostToDevice, stream)), h += vr;
    }
    const size_t db = dfl_park_bytes(snap);
    for (size_t l = 0; db && l < dfl_kc.size(); ++l) {
        ck(cudaMemcpyAsync(dfl_kc[l].p, h, db, cudaMemcpyHostToDevice, stream)), h += db;
        ck(cudaMemcpyAsync(dfl_vc[l].p, h, db, cudaMemcpyHostToDevice, stream)), h += db;
    }
    sync_ck();
    pc_seq = b.meta.tokens; pc_imgs = b.meta.images; pc_snap = snap;
    pc_sys = pc_anchor = 0;  // the rows past the restored ones may belong to the slot's previous conversation
    pc_live = false;
    auto * own = take_state ? std::get_deleter<ParkOwn>(b.parts[1].data) : nullptr;
    if (own && own->buf) { pc_host.reset(own->buf); own->buf = nullptr; }  // the recurrent state comes back without a copy
    else { pc_host = std::make_unique<HostBuf>(b.parts[1].bytes); std::memcpy(pc_host->p, b.parts[1].data.get(), b.parts[1].bytes); }
}

// the active slot's kept state -> the park (the slot is about to hold another conversation)
void Qwen35Engine::park_out() {
    if (!park_) return;
    auto b = kept_blob(true);
    if (!b) return;
    const std::shared_ptr<void> state = b->parts[1].data;  // kept: a state the park cannot take stays with the slot
    const auto put = park_->put(std::move(*b));
    if (put == ConversationStateStore::Put::NoRoom || put == ConversationStateStore::Put::Refused) {
        auto * own = std::get_deleter<ParkOwn>(state);
        pc_host.reset(own->buf); own->buf = nullptr;
        return;
    }
    pc_drop();
    pc_conv = 0;
}

// before a request on the active slot: if a parked conversation shares more of the prompt than the slot's own, the slot's
// state is parked and that one comes back (KV rows; its recurrent state at snap is restored by pc_match as usual)
void Qwen35Engine::park_swap(const std::vector<uint32_t> & prompt, const std::vector<ImageSpanKey> & cur_imgs) {
    if (!park_) return;
    const uint32_t own = pc_shared(pc_seq, pc_imgs, pc_live && !opt.exact, pc_snap, pc_sys, pc_anchor, prompt, cur_imgs);
    uint64_t conv = 0;
    const uint32_t best = park_best(prompt, cur_imgs, &conv);
    if (!conv || best <= own) {
        if (!own) park_out();  // a new conversation takes this slot: keep the one it held
        return;
    }
    park_->protect(conv);  // the slot's own state, parked next, must not take this one's space
    park_out();
    auto b = park_->take(conv, "");
    if (!b) { park_->release(conv); shared_convs_.erase(conv); return; }
    if (shared_convs_.count(conv)) {  // a lent state (share_kept): this slot gets a copy, the entry goes back for the next
        restore_kept(*b, false);
        pc_conv = ++conv_clock;
        const auto put = park_->put(std::move(*b));
        if (put == ConversationStateStore::Put::NoRoom || put == ConversationStateStore::Put::Refused) shared_convs_.erase(conv);
        else park_->retire(conv);
        return;
    }
    restore_kept(*b, true);
    pc_conv = b->meta.conv;
}

// the active slot's kept state, copied into the park under its own key so every slot can resume from it (tqserve lends
// it when requests with one long shared prefix arrive together); retired, so it is the first state dropped for room
uint32_t Qwen35Engine::prefix_reuse(int s, const std::vector<uint32_t> & prompt, const std::vector<PromptImage> & images) const {
    if (!pc_on || s < 0 || s >= nslots) return 0;
    const auto ci = make_image_span_keys(images); const auto & q = parked[size_t(s)];
    const uint32_t own = s == active ? pc_shared(pc_seq, pc_imgs, pc_live && !opt.exact, pc_snap, pc_sys, pc_anchor, prompt, ci)
                                     : pc_shared(q.pc_seq, q.pc_imgs, q.pc_live && !opt.exact, q.pc_snap, q.pc_sys, q.pc_anchor, prompt, ci);
    return std::max(own, park_best(prompt, ci, nullptr));
}
bool Qwen35Engine::share_kept(const std::vector<uint32_t> & prompt, const std::vector<PromptImage> & images) {
    const auto ci = make_image_span_keys(images);
    const bool sys = pc_shared(pc_seq, pc_imgs, false, pc_sys, prompt, ci) > pc_shared(pc_seq, pc_imgs, false, pc_snap, prompt, ci);
    const uint32_t at = sys ? pc_sys : pc_snap;
    if (!park_ || !pc_on || !at || pc_seq.size() < at) return false;
    const std::vector<uint32_t> kept(pc_seq.begin(), pc_seq.begin() + at); const auto kept_imgs = tqllm::clip_image_spans(pc_imgs, at);
    for (uint64_t c : shared_convs_) {
        bool same = false;
        park_->for_each([&](const StateMeta & m) { if (m.conv == c && m.positions == at && m.tokens == kept && m.images == kept_imgs && m.layout == state_layout(at)) same = true; });
        if (same) return true;
    }
    auto b = kept_blob(false, sys);
    if (!b) return false;
    const uint64_t conv = ++conv_clock; b->meta.conv = conv;
    const auto put = park_->put(std::move(*b));
    if (put == ConversationStateStore::Put::NoRoom || put == ConversationStateStore::Put::Refused) return false;
    shared_convs_.insert(conv); park_->retire(conv); return true;
}
std::unique_ptr<StateBlob> Qwen35Engine::export_state(int slot) {
    if (!pc_on || kv_staged || slot < 0 || slot >= nslots) return nullptr;  // staged: no flat copy on the card, see park_init
    select_slot(slot); return kept_blob(false);
}

std::string Qwen35Engine::import_state(int slot, const StateBlob & blob) {
    if (!pc_on) return "conversation state import: needs the prompt cache (--prompt-cache on)";
    if (kv_staged) return "conversation state import: not with old K/V in host memory (--kv-host)";
    if (slot < 0 || slot >= nslots) return "conversation state import: no slot " + std::to_string(slot);
    const uint32_t snap = blob.meta.positions;
    if (!snap || blob.meta.tokens.size() != snap) return "conversation state import: tokens: got " + std::to_string(blob.meta.tokens.size()) + ", want " + std::to_string(snap);
    if (snap >= context_) return "conversation state import: positions: got " + std::to_string(snap) + ", the slot holds " + std::to_string(context_);
    if (const auto why = layout_mismatch(blob.meta.layout, state_layout(snap)); !why.empty()) return "conversation state import: " + why;
    const size_t rec = (conv_state.size() / NSLOT) * (conv_bytes() + rec_bytes());
    if (blob.parts.size() != 2 || blob.parts[0].bytes != kept_kv_bytes(snap) || blob.parts[1].bytes != rec ||
        blob.parts[0].memory != StatePart::Memory::Host || blob.parts[1].memory != StatePart::Memory::Host)
        return "conversation state import: parts: want 2 host parts of " + std::to_string(kept_kv_bytes(snap)) + " and " + std::to_string(rec) + " bytes";
    select_slot(slot); pc_drop();
    StateBlob copy = blob; restore_kept(copy, false); pc_conv = ++conv_clock; return {};
}
std::unique_ptr<StateBlob> Qwen35Engine::export_state_for(const std::vector<uint32_t> & prompt, const std::string & entity) {
    if (!pc_on || kv_staged) return nullptr;
    uint32_t best = 0; int slot = -1;
    static const std::vector<ImageSpanKey> none;
    for (int s = 0; s < nslots; ++s) {
        const uint32_t n = s == active ? pc_shared(pc_seq, pc_imgs, false, pc_snap, prompt, none)
                                       : pc_shared(parked[size_t(s)].pc_seq, parked[size_t(s)].pc_imgs, false, parked[size_t(s)].pc_snap, prompt, none);
        if (n > best) { best = n; slot = s; }
    }
    uint64_t conv = 0;
    const uint32_t in_park = park_best(prompt, none, &conv);
    if (in_park > best && conv) {
        auto b = park_->take(conv, entity);
        if (!b) return nullptr;
        auto copy = std::make_unique<StateBlob>(*b); park_->put(std::move(*b)); return copy;
    }
    if (slot < 0 || !entity.empty()) return nullptr;
    select_slot(slot); return kept_blob(false);
}

// a state fetched from another box into this box's park (a request whose prompt starts with it resumes from there)
std::string Qwen35Engine::adopt_state(StateBlob blob) {
    if (kv_staged) return "conversation state adopt: not with old K/V in host memory (--kv-host)";
    if (!pc_on || !park_) return "conversation state adopt: needs the prompt cache and the prompt park (--prompt-cache on, --np > 1)";
    const uint32_t snap = blob.meta.positions;
    if (!snap || blob.meta.tokens.size() != snap) return "conversation state adopt: tokens do not match the positions";
    if (const auto why = layout_mismatch(blob.meta.layout, state_layout(snap)); !why.empty()) return "conversation state adopt: " + why;
    const size_t rec = (conv_state.size() / NSLOT) * (conv_bytes() + rec_bytes());
    if (blob.parts.size() != 2 || blob.parts[0].bytes != kept_kv_bytes(snap) || blob.parts[1].bytes != rec)
        return "conversation state adopt: parts: want 2 host parts of " + std::to_string(kept_kv_bytes(snap)) + " and " + std::to_string(rec) + " bytes";
    blob.meta.conv = ++conv_clock;  // conversation ids are per box: the owner's id stays with the owner (its ack names it)
    const auto put = park_->put(std::move(blob));
    return put == ConversationStateStore::Put::Stored || put == ConversationStateStore::Put::Replaced ? std::string() : "conversation state adopt: the park has no room";
}

// the fetching box confirmed the transfer: this box's copies go (the park's, and a slot's kept snapshot), so one box holds
// the conversation and a later turn finds the newest state
void Qwen35Engine::release_state(uint64_t conv) {
    if (!conv) return;
    if (park_) park_->evict(conv);
    if (pc_conv == conv) { pc_drop(); pc_seq.clear(); pc_imgs.clear(); pc_conv = 0; }
    for (int s = 0; s < nslots; ++s) {
        if (s == active) continue;
        auto & p = parked[size_t(s)];
        if (p.pc_conv == conv) { p.pc_live = false; p.pc_snap = 0; p.pc_sys = 0; p.pc_anchor = 0; p.pc_seq.clear(); p.pc_imgs.clear(); p.pc_conv = 0; }
    }
}

}  // namespace qwen35_detail
}  // namespace tqllm
