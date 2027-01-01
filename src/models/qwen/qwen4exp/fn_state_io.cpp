// Flash-Next conversation state <-> StateBlob (src/kv/conversation_state.hpp): a slot's prompt-cache snapshot at snap_ = p,
// i.e. what a next turn reuses. Parts, in this order (an absent piece is a part of 0 bytes):
//   per trunk layer l: GDN state, GDN conv history, PLE rows (the snapshot copies), K rows [0, p), V rows [0, p), QSA cells
//   the MTP block (layer = layers): K rows, V rows, QSA cells
//   the PLE token history [0, p) (int32, layer -1)
// QSA cells: int32 {cells, blocks, normalized blocks} then raw [cells][dim], pooled [blocks][dim], normalized [nb][dim] (f32).
// meta.tokens = the slot's tokens [0, p] (the reuse check includes the token at p: the MTP pair p - 1 holds it).
// The layout names the format version, the model files, the rank / layer range and every shape that sizes a part; an
// import refuses any difference, naming the field. Copies go through one pinned host block per state on a copy stream.
#include "fn_engine.hpp"
#include "conversation_state.hpp"
#include "device_free_cuda.hpp"
#include "memory_plan.hpp"
#include "prefill_plan.hpp"
#include "qsa_host_pool.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <mutex>
#include <thread>
#ifdef __linux__
#include <sys/mman.h>
#endif

namespace tqllm::flashnext {
namespace {

// Host blocks for exported conversation states: pageable aligned allocations avoid multi-second OS page-pinning
// (cudaMallocHost) stalls; device-to-host copies stream through a reusable 16 MiB double-buffered pinned bounce ring.
struct PinnedBounce {
    std::mutex m;
    static constexpr size_t kHalf = size_t(16) << 20;
    StagedBlock<char> half[2];
    void ensure() { for (auto & h : half) (void)h.take(kHalf, "conversation state copy"); }
};
PinnedBounce & d2h_bounce() { static PinnedBounce b; return b; }
// A parked state is gigabytes of fresh pageable memory written while the next request waits: the copy out of the bounce
// ring runs on a few threads, which also shares the page faults (51K tokens on a 3090: 1.5 GB took 0.7 s). No
// MADV_HUGEPAGE: with THP defrag=madvise the fault compacts memory first, and parks stalled for 10 to 167 s.
void copy_wide(char * dst, const char * src, size_t n) {
    const size_t parts = n >= (size_t(4) << 20) ? std::min<size_t>(4, std::max(1u, std::thread::hardware_concurrency())) : 1;
    const size_t step = n / parts;
    std::vector<std::future<void>> w;
    for (size_t i = 1; i < parts; ++i)
        w.push_back(std::async(std::launch::async, [=] { std::memcpy(dst + i * step, src + i * step, i + 1 == parts ? n - i * step : step); }));
    std::memcpy(dst, src, parts == 1 ? n : step);
    for (auto & f : w) f.get();
}
// Maps the state block's pages on a few threads while the card copies into the ring, so copy_wide meets mapped pages.
// Advice only (4 KB pages, Linux 5.14+): where it fails the copy faults them as before. The futures join on destruction.
std::vector<std::future<void>> map_ahead(char * block, size_t bytes) {
    std::vector<std::future<void>> w;
#ifdef MADV_POPULATE_WRITE
    constexpr size_t kStep = size_t(16) << 20, kThreads = 4;  // short calls: each holds the process's mapping lock
    if (bytes < 4 * kStep) return w;
    for (size_t t = 0; t < kThreads; ++t)
        w.push_back(std::async(std::launch::async, [=] {
            for (size_t at = t * kStep; at < bytes; at += kThreads * kStep)
                if (madvise(block + at, std::min(kStep, bytes - at), MADV_POPULATE_WRITE) != 0) return;
        }));
#else
    (void) block; (void) bytes;
#endif
    return w;
}
cudaStream_t copy_stream() { static cudaStream_t s = [] { cudaStream_t q = nullptr; ck(cudaStreamCreateWithFlags(&q, cudaStreamNonBlocking)); return q; }(); return s; }

constexpr int kQsaDim = 128, kQsaRatio = 4, kQsaTop = 2048, kQsaHeads = 4;
size_t qsa_bytes(int cells, int nb) { const int blocks = cells / kQsaRatio; return 12 + size_t(cells + blocks + nb) * kQsaDim * sizeof(float); }
std::shared_ptr<char> alloc_host_part(size_t bytes) {
    const size_t n = std::max<size_t>(bytes, 256);
#ifdef __linux__
    // Direct anonymous mmap/munmap returns each layer's pages to the OS immediately on reset instead of trapping
    // hundreds of MB in glibc's heap arena during FIFO state import or eviction.
    void * raw = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) throw std::bad_alloc();
    return std::shared_ptr<char>(static_cast<char *>(raw), [n](char * q) { munmap(q, n); });
#else
    void * raw = nullptr;
    if (posix_memalign(&raw, 4096, n) != 0 || !raw) throw std::bad_alloc();
    return std::shared_ptr<char>(static_cast<char *>(raw), [](char * q) { std::free(q); });
#endif
}

}  // namespace

std::string FlashNextEngine::state_layout(int p) const {
    const auto & cp = *f_.cp; const auto & c = cp.config;
    const auto & kvf = kv_fmt(&cp);
    if (const std::string err = fn_state_io_kv_error(kvf); !err.empty())
        throw std::runtime_error("conversation state layout: " + err);
    std::string model;
    auto file = [&](const std::string & path) {
        std::error_code ec; const auto n = std::filesystem::file_size(path, ec);
        model += (model.empty() ? "" : ",") + std::filesystem::path(path).filename().string() + ":" + (ec ? std::string("?") : std::to_string(n));
    };
    for (const auto & g : f_.ggufs) file(g);
    if (!f_.mtp.empty()) file(f_.mtp);
    const int rank = cp.run.split ? cp.run.split->rank() : 0, world = cp.run.split ? cp.run.split->world() : 1;
    const uint32_t lo = cp.run.split ? cp.run.lr.lo : 0, hi = cp.run.split ? cp.run.lr.hi : uint32_t(c.layers);
    const int channels = (2 * cp.key_heads + cp.value_heads) * cp.state_dim, hist = (c.ple_kernel - 1) * c.ple.ngram;
    return "fmt=fnstate1|engine=flashnext|model=" + model + "|rank=" + std::to_string(rank) + "/" + std::to_string(world) +
           "|layers=" + std::to_string(lo) + ".." + std::to_string(hi) + "/" + std::to_string(c.layers) +
           "|gdn_state=" + std::string(cp.run.gdn_state_f16 ? "f16[" : "f32[") + std::to_string(cp.value_heads) + "][" + std::to_string(cp.state_dim) + "][" + std::to_string(cp.state_dim) + "]" +
           "|gdn_conv=f32[" + std::to_string(cp.conv_kernel - 1) + "][" + std::to_string(channels) + "]" +
           "|ple=f32[" + std::to_string(hist) + "][" + std::to_string(c.hidden * c.hc) + "]" +
           "|kv=" + tqllm::flashnext::fn_kv_state_layout_tag(kvf.name(), kvf.codecs()) + "[" + std::to_string(p) + "][" + std::to_string(cp.attention_kvheads) + "][" + std::to_string(cp.attention_dim) + "]" +
           "|qsa=f32[cells " + std::to_string(p) + "][" + std::to_string(kQsaDim) + "]/" + std::to_string(kQsaRatio) +
           "|history=i32[" + std::to_string(p) + "]";
}

std::unique_ptr<StateBlob> FlashNextEngine::export_state(int slot) {
    const auto lk = ep_lock();
    if (!sharing() || slot < 0 || slot >= int(slots_.size()) || slots_[size_t(slot)].serving_) return nullptr;
    return export_from(slots_[size_t(slot)]);
}

size_t FlashNextEngine::export_bytes(const SlotState & s) const {
    if (!s.model_ || s.snap_ <= 0 || s.seq_.size() <= size_t(s.snap_)) return 0;
    if (!image_snapshot_matches(s.imgs_, s.imgs_, uint32_t(s.snap_))) return 0;
    const auto & cp = *f_.cp; const DecodeModel & m = *s.model_; const int p = s.snap_, L = cp.config.layers;
    const auto & kvf = kv_fmt(&cp);
    if (!fn_state_io_kv_error(kvf).empty()) return 0;
    const size_t row_bf16 = size_t(cp.attention_kvheads) * cp.attention_dim * sizeof(__nv_bfloat16);
    const size_t row_k = kvf.key_bytes(1, cp.attention_kvheads, cp.attention_dim);
    const size_t row_v = kvf.value_bytes(1, cp.attention_kvheads, cp.attention_dim);
    size_t total = 0;
    auto att = [&](int l, const AttentionState & a) {
        const size_t rk = l < L ? row_k : row_bf16, rv = l < L ? row_v : row_bf16;
        if (a.k) total += size_t(p) * rk;
        if (a.v) total += size_t(p) * rv;
        if (const tqllm_cuda::QsaIndexer * q = a.qsa.get()) {
            const int nb = std::min(q->keys().normalized_blocks(), p / kQsaRatio);
            total += qsa_bytes(p, nb);
        }
    };
    for (int l = 0; l < L; ++l) {
        auto at = [l](const std::vector<std::unique_ptr<Device<float>>> & v) { return l < int(v.size()) ? v[size_t(l)].get() : nullptr; };
        for (const Device<float> * d : {at(s.snap_state_), at(s.snap_conv_), at(s.snap_ple_)})
            if (d) total += d->count * sizeof(float);
        att(l, m.att[size_t(l)]);
    }
    att(L, m.mtp_att);
    total += size_t(p) * sizeof(int32_t);
    return total;
}

std::unique_ptr<StateBlob> FlashNextEngine::export_from(SlotState & s, bool consume_slot) {
    if (!s.model_ || s.snap_ <= 0 || s.seq_.size() <= size_t(s.snap_)) return nullptr;
    if (!image_snapshot_matches(s.imgs_, s.imgs_, uint32_t(s.snap_))) return nullptr;
    const auto & cp = *f_.cp; DecodeModel & m = *s.model_; const int p = s.snap_, L = cp.config.layers;
    const auto & kvf = kv_fmt(&cp);
    if (const std::string err = fn_state_io_kv_error(kvf); !err.empty()) {
        std::fprintf(stderr, "tqllm: conversation state export refused: %s\n", err.c_str());
        return nullptr;
    }
    const size_t row_bf16 = size_t(cp.attention_kvheads) * cp.attention_dim * sizeof(__nv_bfloat16);
    const size_t row_k = kvf.key_bytes(1, cp.attention_kvheads, cp.attention_dim);
    const size_t row_v = kvf.value_bytes(1, cp.attention_kvheads, cp.attention_dim);
    ck(cudaDeviceSynchronize());  // once per export: the QSA host mirrors' queued copies have landed
    // verify kept bounds up front and size the shared small-parts block before allocating
    size_t small_total = 0;
    auto check_att = [&](const AttentionState & a) {
        if (a.k || a.v) require(a.len >= p, "conversation state export: attention rows end before the kept position");
        const tqllm_cuda::QsaIndexer * q = a.qsa.get();
        require(!q || (q->size() >= p && q->keys().dim() == kQsaDim && q->keys().ratio() == kQsaRatio),
                "conversation state export: QSA cells end before the kept position");
    };
    for (int l = 0; l < L; ++l) {
        auto at = [l](const std::vector<std::unique_ptr<Device<float>>> & v) { return l < int(v.size()) ? v[size_t(l)].get() : nullptr; };
        for (const Device<float> * d : {at(s.snap_state_), at(s.snap_conv_), at(s.snap_ple_)}) {
            const size_t n = d ? d->count * sizeof(float) : 0;
            small_total += (n + 255) / 256 * 256;
        }
        check_att(m.att[size_t(l)]);
    }
    check_att(m.mtp_att);
    const auto & ht = m.history.tokens();
    require(ht.size() >= size_t(p), "conversation state export: the PLE history ends before the kept position");
    const size_t ht_bytes = size_t(p) * sizeof(int32_t);
    small_total += (ht_bytes + 255) / 256 * 256;

    const cudaStream_t st = copy_stream();
    auto & bounce = d2h_bounce();
    std::lock_guard<std::mutex> bounce_lk(bounce.m);
    std::shared_ptr<char> small_owner;
    auto blob = std::make_unique<StateBlob>();
    std::vector<std::vector<std::future<void>>> mappings;
    struct CopyChunk { char * dst; size_t off, len; };
    std::vector<CopyChunk> pend[2];
    size_t used[2] = {0, 0};
    int cur = 0;
    auto drain = [&](int b) {
        if (!bounce.half[b].copied.busy()) return;
        bounce.half[b].copied.wait("conversation state copy");
        for (const auto & c : pend[b]) copy_wide(c.dst, bounce.half[b].host.data() + c.off, c.len);
        pend[b].clear();
        used[b] = 0;
    };
    auto flip = [&]() {
        if (used[cur]) {
            bounce.half[cur].copied.record(st, "conversation state copy");
            cur ^= 1;
        }
        drain(cur);
    };
    auto queue_d2h = [&](char * dst, const void * dev_src, size_t n) {
        const char * sptr = static_cast<const char *>(dev_src);
        while (n > 0) {
            if (used[cur] == PinnedBounce::kHalf) flip();
            const size_t take = std::min(n, PinnedBounce::kHalf - used[cur]);
            ck(cudaMemcpyAsync(bounce.half[cur].host.data() + used[cur], sptr, take, cudaMemcpyDeviceToHost, st));
            pend[cur].push_back({dst, used[cur], take});
            used[cur] += take;
            sptr += take;
            dst += take;
            n -= take;
        }
    };
    auto alloc_att = [&](size_t bytes) -> std::shared_ptr<char> {
        auto part = alloc_host_part(bytes);
        if (!consume_slot) mappings.push_back(map_ahead(part.get(), bytes));
        return part;
    };
    struct HostCopy { char * dst; const void * src; size_t len; };
    std::vector<HostCopy> host_copies;
    size_t small_off = 0;
    auto export_att_layer = [&](int l, size_t base_idx, AttentionState & a) {
        const size_t rk = l < L ? row_k : row_bf16, rv = l < L ? row_v : row_bf16;
        const KvBuf * bs[2] = {a.k.get(), a.v.get()};
        const size_t rbs[2] = {rk, rv};
        for (int side = 0; side < 2; ++side) {
            StatePart & part = blob->parts[base_idx + size_t(side)];
            part.kind = StatePart::Kind::KvRows;
            part.layer = l;
            const size_t n = bs[side] ? size_t(p) * rbs[side] : 0;
            part.bytes = n;
            if (n) {
                auto buf = alloc_att(n);
                part.data = buf;
                queue_d2h(buf.get(), bs[side]->p, n);
            }
        }
        StatePart & qpart = blob->parts[base_idx + 2];
        qpart.kind = StatePart::Kind::Engine;
        qpart.layer = l;
        if (const tqllm_cuda::QsaIndexer * q = a.qsa.get()) {
            const int nb = std::min(q->keys().normalized_blocks(), p / kQsaRatio);
            const size_t n = qsa_bytes(p, nb);
            qpart.bytes = n;
            auto buf = alloc_att(n);
            qpart.data = buf;
            char * h = buf.get();
            const int32_t hd[3] = {p, p / kQsaRatio, nb}; std::memcpy(h, hd, sizeof hd);
            float * raw = reinterpret_cast<float *>(h + 12), * pooled = raw + size_t(p) * kQsaDim, * norm = pooled + size_t(p / kQsaRatio) * kQsaDim;
            if (const float * hraw = q->keys().host_raw()) {
                if (consume_slot) copy_wide(reinterpret_cast<char *>(raw), reinterpret_cast<const char *>(hraw), size_t(p) * kQsaDim * sizeof(float));
                else host_copies.push_back({reinterpret_cast<char *>(raw), hraw, size_t(p) * kQsaDim * sizeof(float)});
                q->keys().export_cells(p, nullptr, pooled, norm, st);
            } else {
                queue_d2h(reinterpret_cast<char *>(raw), q->keys().raw(), size_t(p) * kQsaDim * sizeof(float));
                q->keys().export_cells(p, nullptr, pooled, norm, st);
            }
        }
        const bool has_host = (a.k && a.k->host_bytes()) || (a.v && a.v->host_bytes()) || (a.qsa && a.qsa->keys().host_bytes());
        if (consume_slot && has_host) {
            flip();
            drain(cur ^ 1);
            ck(cudaStreamSynchronize(st));
            a.k.reset();
            a.v.reset();
            a.qsa.reset();
            tqllm_cuda::qsa_host_pool().clear();
        }
    };
    auto export_layer = [&](int l) {
        if (l == 0) {
            bounce.ensure();
            small_owner = alloc_host_part(small_total);
            blob->parts.resize(size_t(6) * size_t(L) + 4);
        }
        if (l < L) {
            const size_t base = size_t(6) * size_t(l);
            auto at = [l](const std::vector<std::unique_ptr<Device<float>>> & v) { return l < int(v.size()) ? v[size_t(l)].get() : nullptr; };
            const Device<float> * ds[3] = {at(s.snap_state_), at(s.snap_conv_), at(s.snap_ple_)};
            const StatePart::Kind kinds[3] = {StatePart::Kind::Recurrent, StatePart::Kind::Recurrent, StatePart::Kind::Engine};
            for (int i = 0; i < 3; ++i) {
                StatePart & part = blob->parts[base + size_t(i)];
                part.kind = kinds[i];
                part.layer = l;
                const size_t n = ds[i] ? ds[i]->count * sizeof(float) : 0;
                part.bytes = n;
                if (n) {
                    char * dst = small_owner.get() + small_off;
                    part.data = std::shared_ptr<void>(small_owner, dst);
                    queue_d2h(dst, ds[i]->p, n);
                }
                small_off += (n + 255) / 256 * 256;
            }
            export_att_layer(l, base + 3, m.att[size_t(l)]);
        } else {
            export_att_layer(L, size_t(6) * size_t(L), m.mtp_att);
        }
    };
    auto finalize = [&] {
        StatePart & hpart = blob->parts.back();
        hpart.kind = StatePart::Kind::Engine;
        hpart.layer = -1;
        hpart.bytes = ht_bytes;
        if (ht_bytes) {
            char * dst = small_owner.get() + small_off;
            hpart.data = std::shared_ptr<void>(small_owner, dst);
            host_copies.push_back({dst, ht.data(), ht_bytes});
        }
        auto host_fut = std::async(std::launch::async, [&host_copies] {
            for (const auto & hc : host_copies) copy_wide(hc.dst, static_cast<const char *>(hc.src), hc.len);
        });
        flip();
        drain(cur ^ 1);
        host_fut.get();
        mappings.clear();
        ck(cudaStreamSynchronize(st));
        blob->meta.conv = s.conv_;
        blob->meta.positions = uint32_t(p);
        blob->meta.tokens.assign(s.seq_.begin(), s.seq_.begin() + p + 1);
        blob->meta.images = tqllm::clip_image_spans(s.imgs_, uint32_t(p));
        blob->meta.layout = state_layout(p);
        blob->meta.entity = s.cache_salt_;
    };
    auto sync_cleanup = [&] {
        (void) cudaStreamSynchronize(st);
        cudaGetLastError();
        mappings.clear();
        blob.reset();
        small_owner.reset();
    };
    auto drop_slot = [&] {
        s.model_.reset();
        s.drop_snapshot(); s.drop_alt(); s.drop_grid(); s.drop_block(); s.stash_ = false;
        s.seq_.clear(); s.imgs_.clear(); s.snap_ = s.live_ = 0; s.conv_ = 0;
        tqllm::reclaim_host_caches();
    };
    auto log_error = [&](const char * what) {
        std::fprintf(stderr, "tqllm: prompt park: dropped slot state after export failure (%s); the prompt will prefill afresh\n", what);
    };
    return tqllm::run_state_export_layers(
        L, consume_slot, export_layer, finalize, sync_cleanup, drop_slot, log_error) ? std::move(blob) : nullptr;
}

std::string FlashNextEngine::import_state(int slot, const StateBlob & b) {
    const auto lk = ep_lock();
    if (!sharing()) return "conversation state import: needs --prompt-cache on";
    if (slot < 0 || slot >= int(slots_.size())) return "conversation state import: no slot " + std::to_string(slot);
    SlotState & s = slots_[size_t(slot)];
    if (s.serving_) return "conversation state import: slot " + std::to_string(slot) + " is serving a request";
    return import_into(s, b);
}

std::string FlashNextEngine::import_into(SlotState & s, const StateBlob & b, size_t rows, tqllm::StateBlob * consume_blob) {
    const int p = int(b.meta.positions);
    if (p <= 0 || b.meta.tokens.size() != size_t(p) + 1) return "conversation state import: tokens: got " + std::to_string(b.meta.tokens.size()) + ", want " + std::to_string(p + 1);
    if (p + 1 > int(slot_context())) return "conversation state import: positions: got " + std::to_string(p) + ", the slot holds " + std::to_string(slot_context());
    if (!f_.cp) return "conversation state import: engine not initialized";
    if (const std::string err = fn_state_io_kv_error(kv_fmt(f_.cp.get())); !err.empty()) return "conversation state import: " + err;
    if (const auto why = layout_mismatch(b.meta.layout, state_layout(p)); !why.empty()) return "conversation state import: " + why;
    auto & cp = *f_.cp; const auto & c = cp.config; const int L = c.layers;
    if (b.parts.size() != size_t(6 * L + 4)) return "conversation state import: parts: got " + std::to_string(b.parts.size()) + ", want " + std::to_string(6 * L + 4);
    for (const auto & part : b.parts) if (part.memory != StatePart::Memory::Host) return "conversation state import: a device part (host parts only)";
    const auto & kvf_in = kv_fmt(&cp);
    const size_t row_bf16 = size_t(cp.attention_kvheads) * cp.attention_dim * sizeof(__nv_bfloat16);
    const size_t row_k_in = kvf_in.key_bytes(1, cp.attention_kvheads, cp.attention_dim);
    const size_t row_v_in = kvf_in.value_bytes(1, cp.attention_kvheads, cp.attention_dim);
    const size_t gdn_state = size_t(cp.value_heads) * cp.state_dim * cp.state_dim * (cp.run.gdn_state_f16 ? 2 : sizeof(float));
    const size_t gdn_conv = size_t(cp.conv_kernel - 1) * (2 * cp.key_heads + cp.value_heads) * cp.state_dim * sizeof(float);
    const size_t ple = size_t((c.ple_kernel - 1) * c.ple.ngram) * size_t(c.hidden * c.hc) * sizeof(float);
    auto bad = [](const std::string & what, int l, size_t got, size_t want) {
        return "conversation state import: layer " + std::to_string(l) + " " + what + ": got " + std::to_string(got) + " bytes, want 0 or " + std::to_string(want);
    };
    for (int l = 0; l <= L; ++l) {  // every size before anything is replaced
        const size_t base = size_t(6) * size_t(l);
        if (l < L) {
            if (b.parts[base].bytes && b.parts[base].bytes != gdn_state) return bad("GDN state", l, b.parts[base].bytes, gdn_state);
            if (b.parts[base + 1].bytes && b.parts[base + 1].bytes != gdn_conv) return bad("GDN conv", l, b.parts[base + 1].bytes, gdn_conv);
            if (b.parts[base + 2].bytes && b.parts[base + 2].bytes != ple) return bad("PLE rows", l, b.parts[base + 2].bytes, ple);
        }
        const size_t k = l < L ? base + 3 : base;
        const size_t rk = l < L ? row_k_in : row_bf16, rv = l < L ? row_v_in : row_bf16;
        if (b.parts[k].bytes && b.parts[k].bytes != size_t(p) * rk) return bad("K/V rows", l, b.parts[k].bytes, size_t(p) * rk);
        if (b.parts[k + 1].bytes && b.parts[k + 1].bytes != size_t(p) * rv) return bad("K/V rows", l, b.parts[k + 1].bytes, size_t(p) * rv);
        if (const auto & q = b.parts[k + 2]; q.bytes) {
            const auto * hd = static_cast<const int32_t *>(q.data.get());
            if (q.bytes < 12 || hd[0] != p || hd[1] != p / kQsaRatio || hd[2] < 0 || hd[2] > hd[1] || q.bytes != qsa_bytes(p, hd[2]))
                return "conversation state import: layer " + std::to_string(l) + " QSA cells do not match the kept position";
        }
    }
    if (b.parts.back().bytes != size_t(p) * sizeof(int32_t)) return "conversation state import: PLE history: got " + std::to_string(b.parts.back().bytes) + " bytes, want " + std::to_string(size_t(p) * 4);
    // a fresh sequence holding the kept state, and the slot's snapshot of it: the next request resumes through reuse() and
    // restore_snapshot as for a state this slot kept itself
    ck(cudaDeviceSynchronize());
    s.model_.reset(); s.drop_alt(); s.drop_grid(); s.drop_block(); s.stash_ = false;  // the slot's other kept states are another conversation's
    tqllm::reclaim_host_caches();
    s.seq_.clear(); s.snap_ = s.live_ = 0; s.conv_ = 0;
    // the K/V of the kept position plus room for its next turn (a larger request grows it: grow_kept), never the slot context
    rows = std::min<size_t>(size_t(slot_context()), std::max<size_t>(rows ? rows : tqllm::flashnext::cached_sequence_rows(size_t(p), 0, size_t(slot_context())), size_t(p) + 16));
    {   // room: what is short comes from the banks' slots (as grow_kept), never below the verify floor
        ck(tqllm::trim_device_pool());
        size_t fr = tqllm::device_free_bytes();
        const size_t park_rows = (rows + 1023) / 1024 * 1024;
        size_t give = tqllm::flashnext::request_shrink_bytes(f_.mem_shape, f_.mem_run, park_rows, fr, f_.seq_fixed, false);
        if (give && f_.cp->gpu_embd_bytes() > 0) {
            (void) release_gpu_embd_if_loaded("prompt park resume");
            fr = tqllm::device_free_bytes();
            give = tqllm::flashnext::request_shrink_bytes(f_.mem_shape, f_.mem_run, park_rows, fr, f_.seq_fixed, false);
        }
        if (give) {
            const int floor = std::max(int(slots_.size()) * c.topk, tqllm::flashnext::verify_slot_min(f_.drafts, c.topk));
            const int n = banks().shrink(give, floor);
            std::fprintf(stderr, "tqllm: prompt park: the resumed state needs %zu MB more: %d expert banks gave slots back\n", give >> 20, n);
        }
    }
    try {
    s.model_ = std::make_unique<DecodeModel>(cp, *f_.fixtures, *f_.cache, rows);
    s.model_->mtp_experts = f_.mtp_cache.get();
    DecodeModel & m = *s.model_;
    const cudaStream_t st = copy_stream();
    PersistentAlloc keep;
    auto put = [&](std::unique_ptr<Device<float>> & dst, std::unique_ptr<Device<float>> * live, const StatePart & part) {
        if (!part.bytes) { dst.reset(); if (live) live->reset(); return; }
        dst = std::make_unique<Device<float>>(part.bytes / sizeof(float));
        ck(cudaMemcpyAsync(dst->p, part.data.get(), part.bytes, cudaMemcpyHostToDevice, st));
        if (live) *live = std::make_unique<Device<float>>(part.bytes / sizeof(float));  // the sequence's own buffer: restore_snapshot copies into it
    };
    // the same placement as a sequence's own buffers (attention_core, mtp_kv_prefill): VMM only where kv_vmm_pages wants
    // it, a device share of kv_device_rows, and the kept rows laid out as kv_to_host leaves them (oldest on the host)
    const size_t kv_keep = size_t(fn_kv_host_keep(cp));
    const int world = cp.run.split && !cp.run.small_card ? int(cp.run.ranges.size()) : 1;
    auto att = [&](AttentionState & a, size_t k, bool is_mtp) {
        const size_t rk = is_mtp ? row_bf16 : row_k_in, rv = is_mtp ? row_bf16 : row_v_in;
        const int capn = kv_cap(a, cp.rt.kv_capacity);
        if (capn < p) throw std::runtime_error("conversation state import: the attention capacity is below the kept position");
        if (b.parts[k].bytes) {
            const size_t max_rows = std::max(size_t(capn), size_t(cp.rt.kv_capacity_full));
            const bool allow_vmm = kv_host_enabled(&cp) &&
                                   tqllm::flashnext::kv_vmm_pages(tqllm::has_mma_m16n8(), max_rows, kv_keep, world,
                                                                  cp.run.parallel && cp.run.prompt_cache);
            const size_t dev_rows = allow_vmm ? kv_init_device_rows(cp, size_t(capn), kv_keep) : size_t(capn);
            a.k = std::make_unique<KvBuf>(size_t(capn) * rk, max_rows * rk, allow_vmm, dev_rows * rk);
            a.v = std::make_unique<KvBuf>(size_t(capn) * rv, max_rows * rv, allow_vmm, dev_rows * rv);
            const bool moves = tqllm::flashnext::kv_host_moves(size_t(p), kv_keep, world);
            const size_t kept = tqllm::flashnext::kv_host_keep(kv_keep, world);
            for (auto [buf, row] : {std::pair<KvBuf *, size_t>{a.k.get(), rk}, {a.v.get(), rv}})
                buf->place_for_fill(size_t(p) * row, moves ? tqllm::flashnext::kv_host_front(size_t(p), kept, buf->page_rows(row)) : 0);
            ck(cudaMemcpyAsync(a.k->p, b.parts[k].data.get(), b.parts[k].bytes, cudaMemcpyHostToDevice, st));
            ck(cudaMemcpyAsync(a.v->p, b.parts[k + 1].data.get(), b.parts[k + 1].bytes, cudaMemcpyHostToDevice, st));
            a.len = p;
        }
        if (const auto & q = b.parts[k + 2]; q.bytes) {
            const auto * hd = static_cast<const int32_t *>(q.data.get());
            const float * raw = reinterpret_cast<const float *>(static_cast<const char *>(q.data.get()) + 12);
            const float * pooled = raw + size_t(p) * kQsaDim, * norm = pooled + size_t(hd[1]) * kQsaDim;
            a.qsa = std::make_unique<tqllm_cuda::QsaIndexer>(capn, kQsaRatio, kQsaTop, kQsaHeads, kQsaDim, std::min(cp.rotary, kQsaDim), cp.theta, float(cp.epsilon));
            a.qsa->keys().import_cells(p, hd[2], raw, pooled, norm, st);
        }
        if (consume_blob && (b.parts[k].bytes || b.parts[k + 1].bytes || b.parts[k + 2].bytes)) {
            ck(cudaStreamSynchronize(st));
            consume_blob->parts[k].data.reset();
            consume_blob->parts[k + 1].data.reset();
            consume_blob->parts[k + 2].data.reset();
        }
    };
    s.snap_state_.clear(); s.snap_conv_.clear(); s.snap_ple_.clear();
    s.snap_state_.resize(size_t(L)); s.snap_conv_.resize(size_t(L)); s.snap_ple_.resize(size_t(L));
    for (int l = 0; l < L; ++l) {
        const size_t base = size_t(6) * size_t(l);
        put(s.snap_state_[size_t(l)], &m.rec[size_t(l)].state, b.parts[base]);
        put(s.snap_conv_[size_t(l)], &m.rec[size_t(l)].history, b.parts[base + 1]);
        put(s.snap_ple_[size_t(l)], &m.ple_past[size_t(l)], b.parts[base + 2]);
        att(m.att[size_t(l)], base + 3, false);
    }
    att(m.mtp_att, size_t(6) * size_t(L), true);
    const auto * ht = static_cast<const int32_t *>(b.parts.back().data.get());
    m.history.assign(std::vector<int32_t>(ht, ht + p));
    m.position = p;
    ck(cudaStreamSynchronize(st));
    s.seq_.assign(b.meta.tokens.begin(), b.meta.tokens.end());
    s.imgs_ = b.meta.images;
    s.snap_ = p; s.live_ = 0; s.snap_rows_ = 0;
    s.conv_ = b.meta.conv ? b.meta.conv : ++conv_clock_;
    } catch (const std::exception & e) {  // out of device memory: the slot holds nothing, the prompt is read afresh
        cudaDeviceSynchronize(); cudaGetLastError();
        s.model_.reset(); s.snap_state_.clear(); s.snap_conv_.clear(); s.snap_ple_.clear();
        s.seq_.clear(); s.snap_ = s.live_ = 0; s.conv_ = 0;
        return std::string("conversation state import: ") + e.what();
    }
    return {};
}

tqllm::MongrelKvInjector * FlashNextEngine::mongrel_kv_injector() {
#if !TQLLM_ENABLE_MONGRELKV
    return nullptr;
#else
    if (!f_.cp || f_.cp->run.split) return nullptr;
    if (f_.cp->loop_adapter && f_.cp->loop_adapter->active()) return nullptr;
    return this;
#endif
}

tqllm::MongrelKvCapabilities FlashNextEngine::mongrel_kv_capabilities() const {
    tqllm::MongrelKvCapabilities caps;
#if TQLLM_ENABLE_MONGRELKV
    if (!f_.cp || f_.cp->run.split || (f_.cp->loop_adapter && f_.cp->loop_adapter->active())) {
        return caps;
    }
    const auto & cp = *f_.cp;
    const auto & kvf = kv_fmt(&cp);
    if (!fn_mongrel_kv_error(kvf).empty()) {
        return caps;
    }
    caps.supports_mongrel_kv = true;
    caps.supports_hybrid = true;
    caps.format = "mhsp";
    for (int l = 0; l < cp.config.layers; ++l) {
        if (cp.has_tensor("blk." + std::to_string(l) + ".indexer.k_proj.weight") ||
            cp.has_tensor("blk." + std::to_string(l) + ".attn_q.weight")) {
            caps.attn_layers.push_back(uint32_t(l));
        } else {
            caps.recr_layers.push_back(uint32_t(l));
        }
    }
#endif
    return caps;
}

tqllm::MongrelKvGpuCacheStats FlashNextEngine::mongrel_kv_gpu_cache_stats() const {
#if TQLLM_ENABLE_MONGRELKV
    tqllm::MongrelKvGpuCacheStats st = f_.mk_gpu_cache_stats_;
    st.entries = f_.mk_gpu_cache_.size();
    st.bytes = f_.mk_gpu_cache_bytes_;
    return st;
#else
    return {};
#endif
}

void FlashNextEngine::set_mongrel_kv_gpu_cache_limits(const tqllm::MongrelKvGpuCacheLimits & limits) {
#if TQLLM_ENABLE_MONGRELKV
    const auto lk = ep_lock();
    f_.mk_gpu_cache_limits_ = limits;
    if (!f_.mk_gpu_cache_.empty() &&
        (f_.mk_gpu_cache_.size() > f_.mk_gpu_cache_limits_.max_entries ||
         f_.mk_gpu_cache_bytes_ > f_.mk_gpu_cache_limits_.max_bytes)) {
        (void) cudaDeviceSynchronize();
        while (!f_.mk_gpu_cache_.empty() &&
               (f_.mk_gpu_cache_.size() > f_.mk_gpu_cache_limits_.max_entries ||
                f_.mk_gpu_cache_bytes_ > f_.mk_gpu_cache_limits_.max_bytes)) {
            f_.mk_gpu_cache_bytes_ -= f_.mk_gpu_cache_.back().total_device_bytes;
            f_.mk_gpu_cache_.pop_back();
            ++f_.mk_gpu_cache_stats_.evictions;
        }
        if (f_.mk_gpu_cache_.empty()) f_.mk_gpu_cache_bytes_ = 0u;
        (void) cudaDeviceSynchronize();
        (void) tqllm::trim_device_pool();
        (void) cudaGetLastError();
    }
#else
    (void) limits;
#endif
}

void FlashNextEngine::inject_mongrel_kv_test_fault(int mode) {
#if TQLLM_ENABLE_MONGRELKV
    const auto lk = ep_lock();
    f_.mk_test_fault_ = mode;
#else
    (void) mode;
#endif
}

size_t FlashNextEngine::mk_gpu_cache_bytes() const noexcept {
#if TQLLM_ENABLE_MONGRELKV
    return f_.mk_gpu_cache_bytes_;
#else
    return 0u;
#endif
}

size_t FlashNextEngine::reclaim_mk_gpu_cache(size_t target_bytes) {
#if !TQLLM_ENABLE_MONGRELKV
    (void) target_bytes;
    return 0u;
#else
    if (f_.mk_gpu_cache_.empty() || target_bytes == 0u) return 0u;
    size_t freed = 0u;
    ck(cudaDeviceSynchronize());
    while (!f_.mk_gpu_cache_.empty() && freed < target_bytes) {
        const size_t entry_bytes = f_.mk_gpu_cache_.back().total_device_bytes;
        f_.mk_gpu_cache_bytes_ -= entry_bytes;
        freed += entry_bytes;
        ++f_.mk_gpu_cache_stats_.evictions;
        f_.mk_gpu_cache_.pop_back();
    }
    if (f_.mk_gpu_cache_.empty()) f_.mk_gpu_cache_bytes_ = 0u;
    ck(cudaDeviceSynchronize());
    ck(tqllm::trim_device_pool());
    return freed;
#endif
}

void FlashNextEngine::reclaim_mk_gpu_cache_for_plan(size_t plan_need, size_t headroom, size_t extra_free) {
#if !TQLLM_ENABLE_MONGRELKV
    (void) plan_need; (void) headroom; (void) extra_free;
#else
    if (f_.mk_gpu_cache_.empty()) return;
    const size_t fr = tqllm::device_free_bytes();
    const size_t avail = tqllm::prefill_add_sat(fr, extra_free);
    const size_t want_need = tqllm::prefill_add_sat(plan_need, headroom);
    if (avail < want_need) {
        (void) reclaim_mk_gpu_cache(want_need - avail);
    }
#endif
}

void FlashNextEngine::make_prefill_room(size_t short_bytes) {
    const auto lk = ep_lock();
    const auto free_now = [] { return tqllm::device_free_bytes(); };
    const size_t before = free_now();
    const size_t target = tqllm::prefill_add_sat(before, short_bytes);
    if (mk_gpu_cache_bytes() > 0u && short_bytes > 0u) {
        size_t want = short_bytes;
        while (mk_gpu_cache_bytes() > 0u && want > 0u) {
            const size_t fr0 = free_now();
            (void) reclaim_mk_gpu_cache(want);
            const size_t fr1 = free_now();
            if (fr1 >= target) return;
            if (fr1 <= fr0) break;  // sub-granularity free did not move device_free_bytes(); avoid over-evicting
            want = target - fr1;
        }
    }
    if (f_.cp->gpu_embd_bytes() > 0u) {
        (void) release_gpu_embd_if_loaded("prefill plan room");
        if (free_now() >= target) return;
    }
    size_t moved = 0;
    for (auto & sl : slots_)
        if (&sl != &S() && sl.done_ && sl.model_) moved += sl.model_->kv_to_host(tqllm::flashnext::kKeptKvKeepRows);
    if (free_now() < target && f_.cp->fp8_device_bytes() > 0u) {
        ck(cudaDeviceSynchronize());
        if (f_.cp->release_fp8_all() > 0u) ++f_.cp->rt.kv_epoch;
        f_.cp->rt.fp8_plan = {};
        ck(tqllm::trim_device_pool());
    }
    if (free_now() < target) {
        const size_t g0 = free_now();
        const bool had = release_host_gathers();
        if (had) {
            ++f_.cp->rt.bank_epoch; ++f_.cp->rt.kv_epoch;
            ck(tqllm::trim_device_pool());
            std::fprintf(stderr, "tqllm: prefill plan %zu MB short: host K/V gathers released, %+.0f MB free\n",
                         short_bytes >> 20, (double(free_now()) - double(g0)) / 1048576.0);
        }
    }
    if (moved) {
        ++f_.cp->rt.kv_epoch;
        ck(cudaDeviceSynchronize()); ck(tqllm::trim_device_pool());
        const size_t after = free_now();
        std::fprintf(stderr, "tqllm: prefill plan %zu MB short: kept conversations' old positions to host memory, %+.0f MB free (%.0f MB moved)\n",
                     short_bytes >> 20, (double(after) - double(before)) / 1048576.0, moved / 1048576.0);
    }
}

std::string FlashNextEngine::inject_mongrel_kv(int slot, const tqllm::MongrelKvVerifiedPage & page) {
#if !TQLLM_ENABLE_MONGRELKV
    (void) slot; (void) page;
    return "mongrel_kv_disabled: built without MongrelKV support (rebuild with -DTQLLM_MONGRELKV=ON)";
#else
    const auto lk = ep_lock();
    if (!f_.cp || f_.cp->run.split) {
        return "mongrel_kv_unsupported_architecture: Flash-Next layer-split mode does not support MongrelKV";
    }
    if (f_.cp->loop_adapter && f_.cp->loop_adapter->active()) {
        return "mongrel_kv_unsupported_architecture: Flash-Next looped execution does not support MHSP injection";
    }
    if (slot < 0 || slot >= int(slots_.size())) {
        return "mongrel_kv_invalid: Flash-Next slot out of range";
    }
    SlotState & s = slots_[size_t(slot)];
    if (s.serving_) {
        return "mongrel_kv_invalid: Flash-Next slot is currently serving a request";
    }
    if (page.format != tqllm::MongrelKvFormat::Mhsp) {
        return "mongrel_kv_unsupported_architecture: Qwen4 Flash-Next supports MHSP v1/v2 hybrid state pages only";
    }

    auto & cp = *f_.cp;
    const auto & c = cp.config;
    const auto & kvf = kv_fmt(&cp);
    if (const std::string err = fn_mongrel_kv_error(kvf); !err.empty()) {
        return err;
    }

    // Device-wide sync before tearing down `s.model_` so no failed decode on another thread's
    // per-thread stream can still reference freed model memory.
    auto reset_slot_for_mk = [&]() {
        if (s.model_ && s.model_->mtp_pending) {
            try { (void) s.model_->mtp_batch_end(); } catch (...) {}
        }
        ck(cudaDeviceSynchronize());
        s.model_.reset();
        s.drop_snapshot(); s.drop_alt(); s.drop_grid(); s.drop_block(); s.stash_ = false;
        s.seq_.clear(); s.imgs_.clear(); s.snap_ = s.live_ = 0; s.conv_ = 0;
        s.ctx_.clear(); s.ctx_index_.reset();
        s.mk_no_spec_ = false;
        s.mk_mtp_floor_ = 0;
        s.mk_guard_.disarm(); s.mk_tok_hist_.clear();
        tqllm::reclaim_host_caches();
    };

    const uint64_t geom_hash = (static_cast<uint64_t>(c.layers) << 40u) ^
                               (static_cast<uint64_t>(cp.attention_kvheads) << 28u) ^
                               (static_cast<uint64_t>(cp.value_heads) << 16u) ^
                               (static_cast<uint64_t>(cp.state_dim) << 4u) ^
                               (cp.run.gdn_state_f16 ? 1ull : 0ull);
    const uint64_t cur_gen = page.cache_generation;
    const bool use_gpu_cache = (cur_gen != 0u);
    tqllm::MongrelKvGpuCacheKey cache_key;
    if (use_gpu_cache) {
        const bool any_stale_gen = std::any_of(
            f_.mk_gpu_cache_.begin(), f_.mk_gpu_cache_.end(),
            [cur_gen](const FnServe::MkGpuCacheEntry & e) { return e.key.cache_generation != cur_gen; });
        if (any_stale_gen) {
            ck(cudaDeviceSynchronize());
            for (auto it = f_.mk_gpu_cache_.begin(); it != f_.mk_gpu_cache_.end(); ) {
                if (it->key.cache_generation != cur_gen) {
                    f_.mk_gpu_cache_bytes_ -= it->total_device_bytes;
                    it = f_.mk_gpu_cache_.erase(it);
                    ++f_.mk_gpu_cache_stats_.evictions;
                } else {
                    ++it;
                }
            }
            if (f_.mk_gpu_cache_.empty()) f_.mk_gpu_cache_bytes_ = 0u;
            ck(cudaDeviceSynchronize());
            ck(tqllm::trim_device_pool());
        }
        cache_key = tqllm::MongrelKvGpuCacheKey::from_verified(page, slot_context(), geom_hash, cur_gen);
    }

    // Fast path: bounded GPU hydrated source cache hit (skips 40L MHSP decode, 30L V-head permute, FP16 pack, and H2D).
    // Pages without a known host-cache generation (cache_generation == 0) skip lookup & insert.
    // On hit failure (e.g. OOM while cached slabs hold VRAM), evict the failing MRU entry, trim the pool,
    // and fall back cleanly to normal miss hydration instead of wedging repeated requests on the failing hit.
    if (use_gpu_cache) {
        for (auto it = f_.mk_gpu_cache_.begin(); it != f_.mk_gpu_cache_.end(); ++it) {
            if (!(it->key == cache_key)) continue;
            if (auto verr = page.verify_pinned_integrity(); !verr.ok()) {
                return verr.code + ": " + verr.message;
            }
            f_.mk_gpu_cache_.splice(f_.mk_gpu_cache_.begin(), f_.mk_gpu_cache_, it);
            const auto & hit = f_.mk_gpu_cache_.front();
            const int p = hit.n_pos;
            const size_t rows = std::min<size_t>(
                size_t(slot_context()),
                std::max<size_t>(tqllm::flashnext::cached_sequence_rows(size_t(p), 0, size_t(slot_context())),
                                 size_t(p) + 256u));
            bool hit_ok = false;
            try {
                reset_slot_for_mk();
                s.model_ = std::make_unique<DecodeModel>(cp, *f_.fixtures, *f_.cache, rows);
                s.model_->mtp_experts = f_.mtp_cache.get();
                DecodeModel & m = *s.model_;
                // Use cudaStreamPerThread so stream-ordered Device<T> cudaMallocAsync/cudaFreeAsync
                // allocations and D2D/H2D transfers execute in strict stream order.
                const cudaStream_t st = cudaStreamPerThread;
                PersistentAlloc keep;
                const size_t row_bf16 = size_t(cp.attention_kvheads) * size_t(cp.attention_dim) * sizeof(__nv_bfloat16);

                for (const auto & q : hit.qsa) {
                    if (q.layer_id >= m.att.size()) {
                        throw std::runtime_error("cached MHSP QSA layer_id out of range");
                    }
                    AttentionState & a = m.att[q.layer_id];
                    const int capn = kv_cap(a, cp.rt.kv_capacity);
                    if (capn < p) throw std::runtime_error("MHSP QSA attention capacity is below n_pos");
                    const size_t max_rows = std::max(size_t(capn), size_t(cp.rt.kv_capacity_full));
                    a.k = std::make_unique<KvBuf>(size_t(capn) * row_bf16, max_rows * row_bf16, false, size_t(capn) * row_bf16);
                    a.v = std::make_unique<KvBuf>(size_t(capn) * row_bf16, max_rows * row_bf16, false, size_t(capn) * row_bf16);
                    if (q.k_bytes > a.k->bytes || q.v_bytes > a.v->bytes) {
                        throw std::runtime_error("cached MHSP QSA slab exceeds allocated KV buffer");
                    }
                    if (q.k && q.k_bytes > 0u) {
                        ck(cudaMemcpyAsync(a.k->p, q.k->p, q.k_bytes, cudaMemcpyDeviceToDevice, st));
                    }
                    if (q.v && q.v_bytes > 0u) {
                        ck(cudaMemcpyAsync(a.v->p, q.v->p, q.v_bytes, cudaMemcpyDeviceToDevice, st));
                    }
                    a.len = p;
                    if (q.has_indexer && !q.idx_raw_host.empty()) {
                        const float * pooled_ptr = q.idx_pooled_host.empty() ? nullptr : q.idx_pooled_host.data();
                        a.qsa = std::make_unique<tqllm_cuda::QsaIndexer>(
                            capn, kQsaRatio, kQsaTop, kQsaHeads, kQsaDim,
                            std::min(cp.rotary, kQsaDim), cp.theta, float(cp.epsilon));
                        a.qsa->keys().import_cells(
                            p, q.normalized_blocks, q.idx_raw_host.data(),
                            q.pass_pooled ? pooled_ptr : nullptr,
                            q.pass_normalized ? pooled_ptr : nullptr, st);
                    }
                }
                for (const auto & g : hit.gdn) {
                    if (g.layer_id >= m.rec.size()) {
                        throw std::runtime_error("cached MHSP GDN layer_id out of range");
                    }
                    auto & rs = m.rec[g.layer_id];
                    rs.state = std::make_unique<Device<float>>(g.state->count);
                    if (g.state && g.state_bytes > 0u) {
                        ck(cudaMemcpyAsync(rs.state->p, g.state->p, g.state_bytes, cudaMemcpyDeviceToDevice, st));
                    }
                    rs.history = std::make_unique<Device<float>>(g.conv->count);
                    if (g.conv && g.conv_bytes > 0u) {
                        ck(cudaMemcpyAsync(rs.history->p, g.conv->p, g.conv_bytes, cudaMemcpyDeviceToDevice, st));
                    }
                }
                if (hit.has_ple && hit.ple_conv && hit.ple_bytes > 0u) {
                    auto & ple_dst = m.ple_past[hit.ple_index];
                    ple_dst = std::make_unique<Device<float>>(hit.ple_conv->count);
                    ck(cudaMemcpyAsync(ple_dst->p, hit.ple_conv->p, hit.ple_bytes, cudaMemcpyDeviceToDevice, st));
                }
                if (f_.mk_test_fault_ == 2) {
                    f_.mk_test_fault_ = 0;
                    throw std::runtime_error("injected Flash-Next GPU cache hit fault");
                }
                std::vector<int32_t> tok_i32(hit.tok_hist.size());
                for (size_t i = 0; i < hit.tok_hist.size(); ++i) tok_i32[i] = int32_t(hit.tok_hist[i]);
                m.history.assign(std::move(tok_i32));
                m.position = p;
                ck(cudaStreamSynchronize(st));

                s.mk_guard_.arm(uint32_t(p), page.pinned_sha256);
                s.mk_no_spec_ = true;
                s.mk_mtp_floor_ = 0;
                s.cache_salt_ = page.isolation_salt;
                s.mk_tok_hist_ = hit.tok_hist;
                ++f_.mk_gpu_cache_stats_.hits;
                hit_ok = true;
            } catch (...) {
                (void) cudaDeviceSynchronize();
                (void) cudaGetLastError();
                s.model_.reset();
                s.mk_no_spec_ = false;
                s.mk_mtp_floor_ = 0;
                s.mk_guard_.disarm();
                s.mk_tok_hist_.clear();
                if (!f_.mk_gpu_cache_.empty()) {
                    f_.mk_gpu_cache_bytes_ -= f_.mk_gpu_cache_.front().total_device_bytes;
                    f_.mk_gpu_cache_.pop_front();
                    ++f_.mk_gpu_cache_stats_.evictions;
                }
                if (f_.mk_gpu_cache_.empty()) f_.mk_gpu_cache_bytes_ = 0u;
                ++f_.mk_gpu_cache_stats_.hit_fallbacks;
                ++f_.mk_gpu_cache_stats_.rollbacks;
                (void) cudaDeviceSynchronize();
                (void) tqllm::trim_device_pool();
                (void) cudaGetLastError();
            }
            if (hit_ok) return {};
            break;
        }
        ++f_.mk_gpu_cache_stats_.misses;
    }

    // Phase 1: dynamically build target contract from loaded checkpoint and stage on host (zero GPU mutation on error).
    tqllm::MhspTargetContract contract;
    contract.supports_mhsp = true;
    contract.context_length = slot_context();
    contract.vocab_size = uint32_t(cp.head_resident().m.rows);
    contract.n_layers = uint32_t(c.layers);
    contract.qsa_kv_heads = uint32_t(cp.attention_kvheads);
    contract.qsa_head_dim = uint32_t(cp.attention_dim);
    contract.gdn_conv_dim = uint32_t((2 * cp.key_heads + cp.value_heads) * cp.state_dim);
    contract.gdn_conv_kernel = uint32_t(cp.conv_kernel);
    contract.gdn_n_heads = uint32_t(cp.value_heads);
    contract.gdn_head_dim = uint32_t(cp.state_dim);
    contract.idx_head_dim = uint32_t(c.index_dim);
    contract.idx_pool_stride = uint32_t(kQsaRatio);
    contract.ple_conv_k = uint32_t(c.ple_kernel);
    contract.ple_ngram = uint32_t(c.ple.ngram);
    contract.ple_dim = uint32_t(c.hidden * c.hc);
    contract.layer_types.resize(size_t(c.layers), 0u);
    contract.slot_indices.resize(size_t(c.layers), 0u);
    for (int l = 0; l < c.layers; ++l) {
        const bool is_qsa = cp.has_tensor("blk." + std::to_string(l) + ".indexer.k_proj.weight") ||
                            cp.has_tensor("blk." + std::to_string(l) + ".attn_q.weight");
        if (is_qsa) {
            contract.layer_types[size_t(l)] = 2u;  // MK_MHSP_LAYER_TYPE_QSA
            contract.slot_indices[size_t(l)] = uint32_t(l);
            ++contract.n_qsa;
        } else {
            contract.layer_types[size_t(l)] = 1u;  // MK_MHSP_LAYER_TYPE_GDN
            contract.slot_indices[size_t(l)] = uint32_t(l);
            ++contract.n_gdn;
        }
    }

    tqllm::MhspHydrationPlan plan;
    if (const auto err = tqllm::plan_mhsp_hydration(page, contract, plan, tqllm::MongrelKvStageMode::Bf16Direct); !err.ok()) {
        return err.code + ": " + err.message;
    }
    const int p = int(plan.n_pos);
    if (p <= 0 || p + 16 > int(slot_context())) {
        return "mongrel_kv_invalid: MHSP n_pos out of slot context bounds";
    }
    if (!c.ple_layers.empty()) {
        if (!plan.has_ple || int(plan.ple_index) != c.ple_layers[0]) {
            return "mongrel_kv_invalid: MHSP PLE layer index mismatches loaded Qwen4 checkpoint";
        }
    }
    if (plan.tok_hist.size() != size_t(p)) {
        return "mongrel_kv_invalid: MHSP tok_hist length mismatches n_pos";
    }

    // Prepare host GDN state (HF->GGUF V-head permutation when !cp.gdn_grouped_heads, plus FP16 packing if gdn_state_f16)
    // and GDN conv_state (HF->GGUF V-channel permutation when !cp.gdn_grouped_heads) BEFORE touching GPU state!
    struct StagedGdnHost {
        uint32_t layer_id = 0;
        std::vector<float> state_f32;
        std::vector<uint16_t> state_f16;
        std::vector<float> conv_f32;
    };
    std::vector<StagedGdnHost> gdn_host;
    gdn_host.reserve(contract.n_gdn);
    const bool permute_gguf = !cp.gdn_grouped_heads && cp.value_heads > cp.key_heads;
    size_t total_upload_bytes = 0u;
    for (const auto & sl : plan.layers) {
        if (sl.layer_type == 2u) {
            total_upload_bytes += sl.k_bf16_bytes() + sl.v_bf16_bytes();
            continue;
        }
        if (sl.layer_type != 1u) continue;  // GDN
        StagedGdnHost h;
        h.layer_id = sl.layer_id;
        if (permute_gguf) {
            const auto es = tqllm::permute_gdn_state_v_heads(
                sl.gdn_state, uint32_t(cp.key_heads), uint32_t(cp.value_heads),
                uint32_t(cp.state_dim * cp.state_dim), true, h.state_f32);
            if (!es.ok()) return es.code + ": " + es.message;
            const auto ec = tqllm::permute_gdn_conv_v_channels(
                sl.conv_state, uint32_t(cp.conv_kernel - 1), uint32_t(cp.key_heads),
                uint32_t(cp.value_heads), uint32_t(cp.state_dim), uint32_t(cp.state_dim),
                true, h.conv_f32);
            if (!ec.ok()) return ec.code + ": " + ec.message;
        } else {
            h.state_f32 = sl.gdn_state;
            h.conv_f32 = sl.conv_state;
        }
        if (cp.run.gdn_state_f16) {
            h.state_f16.resize(h.state_f32.size());
            for (size_t i = 0; i < h.state_f32.size(); ++i) {
                const float v = h.state_f32[i];
                if (!std::isfinite(v) || std::fabs(v) > 65504.0f) {
                    return "mongrel_kv_invalid: MHSP GDN state overflows FP16 gdn_state_f16 range";
                }
                const __half hv = __float2half_rn(v);
                std::memcpy(&h.state_f16[i], &hv, sizeof(uint16_t));
            }
            total_upload_bytes += h.state_f16.size() * sizeof(uint16_t) + h.conv_f32.size() * sizeof(float);
        } else {
            total_upload_bytes += h.state_f32.size() * sizeof(float) + h.conv_f32.size() * sizeof(float);
        }
        gdn_host.push_back(std::move(h));
    }
    if (plan.has_ple && !plan.ple_conv.empty()) {
        total_upload_bytes += plan.ple_conv.size() * sizeof(float);
    }

    // Phase 2: atomic device allocation & pinned-ring upload into fresh DecodeModel (stream-scoped sync).
    if (!f_.mk_upload_ && total_upload_bytes >= tqllm::kMongrelKvStripedUploadMinBytes) {
        (void) f_.mk_upload_.try_init(tqllm::kMongrelKvStripedUploadSlotBytes);
    }
    auto upload_buf = [&](void * dst, const void * src, size_t bytes, cudaStream_t st, const char * what) {
        if (bytes == 0u) return;
        if (f_.mk_upload_) {
            f_.mk_upload_.upload(dst, src, bytes, st, what);
        } else {
            ck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, st));
        }
    };

    const size_t rows = std::min<size_t>(
        size_t(slot_context()),
        std::max<size_t>(tqllm::flashnext::cached_sequence_rows(size_t(p), 0, size_t(slot_context())),
                         size_t(p) + 256u));
    // Keep async H2D indexer raw-key staging buffers outside try so they outlive catch's stream sync.
    std::vector<std::vector<float>> idx_raw_keep;
    std::vector<std::pair<uint32_t, size_t>> qsa_idx_map;
    try {
        reset_slot_for_mk();
        s.model_ = std::make_unique<DecodeModel>(cp, *f_.fixtures, *f_.cache, rows);
        s.model_->mtp_experts = f_.mtp_cache.get();
        DecodeModel & m = *s.model_;
        // Use cudaStreamPerThread so stream-ordered Device<T> cudaMallocAsync/cudaFreeAsync
        // allocations and uploads execute in strict stream order.
        const cudaStream_t st = cudaStreamPerThread;
        PersistentAlloc keep;

        const size_t row_bf16 = size_t(cp.attention_kvheads) * size_t(cp.attention_dim) * sizeof(__nv_bfloat16);
        idx_raw_keep.reserve(contract.n_qsa);
        qsa_idx_map.reserve(contract.n_qsa);
        for (const auto & sl : plan.layers) {
            if (sl.layer_type != 2u) continue;  // QSA
            AttentionState & a = m.att[sl.layer_id];
            const int capn = kv_cap(a, cp.rt.kv_capacity);
            if (capn < p) {
                throw std::runtime_error("MHSP QSA attention capacity is below n_pos");
            }
            const size_t max_rows = std::max(size_t(capn), size_t(cp.rt.kv_capacity_full));
            a.k = std::make_unique<KvBuf>(size_t(capn) * row_bf16, max_rows * row_bf16, false, size_t(capn) * row_bf16);
            a.v = std::make_unique<KvBuf>(size_t(capn) * row_bf16, max_rows * row_bf16, false, size_t(capn) * row_bf16);
            upload_buf(a.k->p, sl.k_bf16_raw(), sl.k_bf16_bytes(), st, "qwen4 mongrelkv K upload");
            upload_buf(a.v->p, sl.v_bf16_raw(), sl.v_bf16_bytes(), st, "qwen4 mongrelkv V upload");
            a.len = p;

            if (sl.has_indexer && cp.has_tensor("blk." + std::to_string(sl.layer_id) + ".indexer.k_proj.weight")) {
                const size_t raw_slot = idx_raw_keep.size();
                idx_raw_keep.emplace_back(size_t(p) * size_t(kQsaDim), 0.0f);
                qsa_idx_map.emplace_back(sl.layer_id, raw_slot);
                auto & raw_host = idx_raw_keep.back();
                const uint32_t take = std::min<uint32_t>(sl.idx_ring_len, uint32_t(p));
                const size_t start_row = size_t(p) - size_t(take);
                if (take > 0 && sl.idx_ring_linearized.size() >= size_t(take) * size_t(kQsaDim)) {
                    std::memcpy(raw_host.data() + start_row * size_t(kQsaDim),
                                sl.idx_ring_linearized.data(),
                                size_t(take) * size_t(kQsaDim) * sizeof(float));
                }
                const float * pooled_ptr = sl.idx_pooled.empty() ? nullptr : sl.idx_pooled.data();
                const auto qsa_args = tqllm::mhsp_qsa_import_args(
                    pooled_ptr != nullptr, sl.idx_n_pooled, p, kQsaRatio);
                a.qsa = std::make_unique<tqllm_cuda::QsaIndexer>(
                    capn, kQsaRatio, kQsaTop, kQsaHeads, kQsaDim,
                    std::min(cp.rotary, kQsaDim), cp.theta, float(cp.epsilon));
                a.qsa->keys().import_cells(
                    p, qsa_args.normalized_blocks, raw_host.data(),
                    qsa_args.pass_pooled ? pooled_ptr : nullptr,
                    qsa_args.pass_normalized ? pooled_ptr : nullptr, st);
            }
        }

        for (const auto & gh : gdn_host) {
            auto & rs = m.rec[gh.layer_id];
            if (cp.run.gdn_state_f16) {
                const size_t f32_words = (gh.state_f16.size() * sizeof(uint16_t) + sizeof(float) - 1u) / sizeof(float);
                rs.state = std::make_unique<Device<float>>(f32_words);
                upload_buf(rs.state->p, gh.state_f16.data(), gh.state_f16.size() * sizeof(uint16_t),
                           st, "qwen4 mongrelkv gdn f16 upload");
            } else {
                rs.state = std::make_unique<Device<float>>(gh.state_f32.size());
                upload_buf(rs.state->p, gh.state_f32.data(), gh.state_f32.size() * sizeof(float),
                           st, "qwen4 mongrelkv gdn f32 upload");
            }
            rs.history = std::make_unique<Device<float>>(gh.conv_f32.size());
            upload_buf(rs.history->p, gh.conv_f32.data(), gh.conv_f32.size() * sizeof(float),
                       st, "qwen4 mongrelkv gdn conv upload");
        }

        if (plan.has_ple && !plan.ple_conv.empty()) {
            auto & ple_dst = m.ple_past[plan.ple_index];
            ple_dst = std::make_unique<Device<float>>(plan.ple_conv.size());
            upload_buf(ple_dst->p, plan.ple_conv.data(), plan.ple_conv.size() * sizeof(float),
                       st, "qwen4 mongrelkv ple upload");
        }

        if (f_.mk_test_fault_ == 1) {
            f_.mk_test_fault_ = 0;
            throw std::runtime_error("injected Flash-Next MHSP upload fault");
        }
        std::vector<int32_t> tok_i32(plan.tok_hist.size());
        for (size_t i = 0; i < plan.tok_hist.size(); ++i) tok_i32[i] = int32_t(plan.tok_hist[i]);
        m.history.assign(std::move(tok_i32));
        m.position = p;
        ck(cudaStreamSynchronize(st));

        // Best-effort populate bounded GPU hydrated source cache via D2D copies when VRAM headroom permits.
        // Keep `ce` declared outside try so any in-flight D2D copies on `st` drain before destruction on throw.
        if (use_gpu_cache && total_upload_bytes > 0u && f_.mk_gpu_cache_limits_.max_entries > 0u &&
            total_upload_bytes <= f_.mk_gpu_cache_limits_.max_bytes) {
            const size_t free_b = tqllm::device_free_bytes();
            const bool has_headroom =
                free_b > total_upload_bytes && (free_b - total_upload_bytes) > f_.mk_gpu_cache_limits_.min_free_bytes;
            if (!has_headroom) {
                ++f_.mk_gpu_cache_stats_.headroom_skips;
            } else {
                FnServe::MkGpuCacheEntry ce;
                try {
                    while (!f_.mk_gpu_cache_.empty() &&
                           (f_.mk_gpu_cache_.size() >= f_.mk_gpu_cache_limits_.max_entries ||
                            f_.mk_gpu_cache_bytes_ + total_upload_bytes > f_.mk_gpu_cache_limits_.max_bytes)) {
                        f_.mk_gpu_cache_bytes_ -= f_.mk_gpu_cache_.back().total_device_bytes;
                        f_.mk_gpu_cache_.pop_back();
                        ++f_.mk_gpu_cache_stats_.evictions;
                    }
                    ce.key = cache_key;
                    ce.n_pos = p;
                    ce.tok_hist = plan.tok_hist;
                    ce.total_device_bytes = total_upload_bytes;
                    ce.qsa.reserve(contract.n_qsa);
                    for (const auto & sl : plan.layers) {
                        if (sl.layer_type != 2u) continue;
                        const AttentionState & a = m.att[sl.layer_id];
                        FnServe::MkQsaGpuSlab qs;
                        qs.layer_id = sl.layer_id;
                        qs.k_bytes = sl.k_bf16_bytes();
                        qs.v_bytes = sl.v_bf16_bytes();
                        qs.k = std::make_unique<Device<uint16_t>>(qs.k_bytes / sizeof(uint16_t));
                        qs.v = std::make_unique<Device<uint16_t>>(qs.v_bytes / sizeof(uint16_t));
                        for (const auto & [lid, raw_slot] : qsa_idx_map) {
                            if (lid != sl.layer_id) continue;
                            qs.has_indexer = true;
                            const auto qsa_args = tqllm::mhsp_qsa_import_args(
                                !sl.idx_pooled.empty(), sl.idx_n_pooled, p, kQsaRatio);
                            qs.normalized_blocks = qsa_args.normalized_blocks;
                            qs.pass_pooled = qsa_args.pass_pooled;
                            qs.pass_normalized = qsa_args.pass_normalized;
                            qs.idx_raw_host = idx_raw_keep[raw_slot];
                            qs.idx_pooled_host = sl.idx_pooled;
                            break;
                        }
                        ce.qsa.push_back(std::move(qs));
                        auto & dst = ce.qsa.back();
                        if (dst.k_bytes > 0u) {
                            ck(cudaMemcpyAsync(dst.k->p, a.k->p, dst.k_bytes, cudaMemcpyDeviceToDevice, st));
                        }
                        if (dst.v_bytes > 0u) {
                            ck(cudaMemcpyAsync(dst.v->p, a.v->p, dst.v_bytes, cudaMemcpyDeviceToDevice, st));
                        }
                    }
                    ce.gdn.reserve(gdn_host.size());
                    for (const auto & gh : gdn_host) {
                        const auto & rs = m.rec[gh.layer_id];
                        FnServe::MkGdnGpuSlab gs;
                        gs.layer_id = gh.layer_id;
                        gs.state_bytes = cp.run.gdn_state_f16
                            ? (gh.state_f16.size() * sizeof(uint16_t))
                            : (gh.state_f32.size() * sizeof(float));
                        gs.conv_bytes = gh.conv_f32.size() * sizeof(float);
                        gs.state = std::make_unique<Device<float>>(rs.state->count);
                        gs.conv = std::make_unique<Device<float>>(rs.history->count);
                        ce.gdn.push_back(std::move(gs));
                        auto & dst = ce.gdn.back();
                        if (dst.state_bytes > 0u) {
                            ck(cudaMemcpyAsync(dst.state->p, rs.state->p, dst.state_bytes, cudaMemcpyDeviceToDevice, st));
                        }
                        if (dst.conv_bytes > 0u) {
                            ck(cudaMemcpyAsync(dst.conv->p, rs.history->p, dst.conv_bytes, cudaMemcpyDeviceToDevice, st));
                        }
                    }
                    if (plan.has_ple && !plan.ple_conv.empty()) {
                        const auto & ple_src = m.ple_past[plan.ple_index];
                        ce.has_ple = true;
                        ce.ple_index = plan.ple_index;
                        ce.ple_bytes = plan.ple_conv.size() * sizeof(float);
                        ce.ple_conv = std::make_unique<Device<float>>(ple_src->count);
                        if (ce.ple_bytes > 0u) {
                            ck(cudaMemcpyAsync(ce.ple_conv->p, ple_src->p, ce.ple_bytes, cudaMemcpyDeviceToDevice, st));
                        }
                    }
                    ck(cudaStreamSynchronize(st));
                    f_.mk_gpu_cache_.push_front(std::move(ce));
                    f_.mk_gpu_cache_bytes_ += f_.mk_gpu_cache_.front().total_device_bytes;
                } catch (...) {
                    (void) cudaStreamSynchronize(st);
                    (void) cudaGetLastError();
                }
            }
        }

        s.mk_guard_.arm(uint32_t(p), page.pinned_sha256);
        s.mk_no_spec_ = true;
        s.mk_mtp_floor_ = 0;
        s.cache_salt_ = page.isolation_salt;
        s.mk_tok_hist_ = std::move(plan.tok_hist);
    } catch (const std::exception & e) {
        (void) cudaDeviceSynchronize();
        (void) cudaGetLastError();
        f_.mk_upload_.reset();
        s.model_.reset();
        s.mk_no_spec_ = false;
        s.mk_mtp_floor_ = 0;
        s.mk_guard_.disarm();
        s.mk_tok_hist_.clear();
        ++f_.mk_gpu_cache_stats_.rollbacks;
        return std::string("mongrel_kv_invalid: Flash-Next MHSP upload failed: ") + e.what();
    } catch (...) {
        (void) cudaDeviceSynchronize();
        (void) cudaGetLastError();
        f_.mk_upload_.reset();
        s.model_.reset();
        s.mk_no_spec_ = false;
        s.mk_mtp_floor_ = 0;
        s.mk_guard_.disarm();
        s.mk_tok_hist_.clear();
        ++f_.mk_gpu_cache_stats_.rollbacks;
        return "mongrel_kv_invalid: Flash-Next MHSP upload failed";
    }
    return {};
#endif
}

void FlashNextEngine::clear_mongrel_kv(int slot) noexcept {
#if !TQLLM_ENABLE_MONGRELKV
    (void) slot;
#else
    try {
        const auto lk = ep_lock();
        if (slot < 0 || slot >= int(slots_.size())) return;
        SlotState & s = slots_[size_t(slot)];
        const bool was_mk = s.mk_guard_.active();
        const uint64_t conv = s.conv_;
        if (s.model_ && s.model_->mtp_pending) {
            try { (void) s.model_->mtp_batch_end(); } catch (...) {}
        }
        (void) cudaDeviceSynchronize();
        (void) cudaGetLastError();
        s.model_.reset();
        s.drop_snapshot(); s.drop_alt(); s.drop_grid(); s.drop_block(); s.stash_ = false;
        s.seq_.clear(); s.imgs_.clear(); s.snap_ = s.live_ = 0; s.conv_ = 0;
        s.ctx_.clear(); s.ctx_index_.reset();
        s.mk_no_spec_ = false;
        s.mk_mtp_floor_ = 0;
        s.mk_guard_.disarm();
        s.mk_tok_hist_.clear();
        if (was_mk) {
            if (park_ && conv) park_->evict(conv);
            s.cache_salt_.clear();
        }
    } catch (...) {
        (void) cudaGetLastError();
    }
#endif
}

void FlashNextEngine::set_cache_salt(int slot, const std::string & salt) {
#if !TQLLM_ENABLE_MONGRELKV
    (void) slot; (void) salt;
#else
    const auto lk = ep_lock();
    if (slot < 0 || slot >= int(slots_.size())) return;
    slots_[size_t(slot)].cache_salt_ = salt;
#endif
}

}  // namespace tqllm::flashnext

namespace tqllm::flashnext {

void FlashNextEngine::park_init() {
    const int want = f_.cp->run.prompt_park;
    if (!sharing() || want == 0) return;
    // GB10: pinned host memory is the unified memory the expert banks use, so the park has a byte cap besides its count
    StateStoreOptions o; o.spaces = tqllm::flashnext::park_spaces(want, slots_.size()); o.byte_budget = 1;  // set at each park (park_budget)
    park_ = make_state_store("local", o);
    if (f_.cp->run.unified_memory)
        std::fprintf(stderr, "tqllm: prompt park: up to %d kept conversations outside the slots, pinned host memory min(4 GB, (free - 20 GB) / 2) at each park\n", o.spaces);
    else {
        const double gb = double(tqllm::flashnext::kParkGB), ram = double(tqllm::host_ram_bytes()) / gb;
        std::fprintf(stderr, "tqllm: prompt park: up to %d kept conversations outside the slots, pinned host memory min(%.1f GB, (available - %.1f GB) / 2) at each park\n",
                     o.spaces, std::min(ram / 4, 16.0), double(tqllm::flashnext::park_reserve_bytes(false, tqllm::host_ram_bytes())) / gb);
    }
}

int FlashNextEngine::park_best(const std::vector<uint32_t> & prompt, const std::vector<tqllm::ImageSpanKey> & cur_imgs, const std::string & entity, uint64_t * conv) const {
    int best = 0;
    if (conv) *conv = 0;
    if (!park_) return 0;
    park_->for_each([&](const StateMeta & m) {
        if (m.entity != entity) return;
        const int n = reusable_prefix(m.tokens, m.images, int(m.positions), prompt, cur_imgs);
        if (n > best) { best = n; if (conv) *conv = m.conv; }
    });
    return best;
}

void FlashNextEngine::park_note(const char * what, ConversationStateStore::Put put) const {
    static const bool each = tqllm::debug_on("park");
    const auto st = park_->stats();
    const bool notable = put == ConversationStateStore::Put::NoRoom || put == ConversationStateStore::Put::Refused;
    if (!each && !notable && (st.stored + st.replaced) % 32 != 1) return;  // every 32nd park, and every one it could not keep
    int n = 0; park_->for_each([&](const StateMeta &) { ++n; });
    static const char * names[] = {"stored", "replaced", "no room", "refused"};
    std::fprintf(stderr, "tqllm: prompt park: %s (%s): %d conversations, %.2f GB; stored %llu, taken %llu, evicted %llu, no room %llu\n",
                 what, names[int(put)], n, double(st.bytes) / (1 << 30), (unsigned long long) (st.stored + st.replaced),
                 (unsigned long long) st.taken, (unsigned long long) (st.dead_overwritten + st.live_evicted), (unsigned long long) st.no_room);
}

// free memory for the park: the device's on unified memory (GB10: the system's), else the host RAM this process can take
static size_t park_free_bytes(bool unified) {
    if (unified) return tqllm::device_free_bytes();
    std::ifstream in("/proc/meminfo");
    return tqllm::host_available_bytes(in ? std::string(std::istreambuf_iterator<char>(in), {}) : std::string());
}

// The park's byte budget now (decode_rules.hpp park_budget_bytes), including reclaim_bytes of host state the outgoing
// slot is about to release
size_t FlashNextEngine::park_budget(size_t reclaim_bytes) const {
    const bool unified = f_.cp->run.unified_memory;
    const size_t held = park_->stats().bytes;
    return tqllm::flashnext::park_budget_bytes(unified, held, park_free_bytes(unified), tqllm::host_ram_bytes(), reclaim_bytes);
}

// before a request on the active slot: if a parked conversation shares more of the prompt than the slot's own kept state,
// the slot's state is parked and that one is imported into it; a new conversation parks the slot's old one
bool FlashNextEngine::park_out(SlotState & sl, bool consume_slot) {
    if (sl.mk_guard_.active()) return false;
    if (!park_) { static bool tried = false; if (tried) return false; tried = true; park_init(); if (!park_) return false; }
    if (!sl.model_ || sl.snap_ <= 0) return false;
    const size_t need = export_bytes(sl);
    if (!need) return false;
    const bool unified = f_.cp->run.unified_memory;
    if (!unified) tqllm::reclaim_host_caches();
    const size_t reclaim = (!unified && consume_slot) ? sl.model_->host_state_bytes() : 0;
    const size_t budget = park_budget(reclaim);
    static size_t said = SIZE_MAX;
    if (budget != said && (budget == 0 || said == SIZE_MAX || budget < said / 2 || budget > said * 2)) {  // on large changes only
        said = budget;
        std::fprintf(stderr, "tqllm: prompt park: budget %.2f GB (%.1f GB free, %.2f GB held)\n", double(budget) / (1 << 30),
                     double(park_free_bytes(unified)) / (1 << 30), double(park_->stats().bytes) / (1 << 30));
    }
    park_->set_byte_budget(budget ? budget : 1);
    if (budget < size_t(64) << 20) return false;  // no room above the reserve: keep caller informed so long chats are not dropped silently
    const uint64_t conv = sl.conv_;
    if (!park_->make_room(conv, need)) {
        const double gb = double(tqllm::flashnext::kParkGB);
        std::fprintf(stderr, "tqllm: prompt park: skipped (%.2f GB > %.2f GB budget or protected)\n",
                     double(need) / gb, double(budget) / gb);
        return false;
    }
    static const bool trace = tqllm::debug_on("park");
    const auto t0 = std::chrono::steady_clock::now();
    auto b = export_from(sl, consume_slot && reclaim > 0);
    if (!b) return false;
    const uint32_t at = b->meta.positions;
    const auto put = park_->put(std::move(*b));
    park_note("parked", put);
    if (trace) std::fprintf(stderr, "tqllm: park: parked conv %llu at %u in %.0f ms\n", (unsigned long long) conv, at,
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return put == tqllm::ConversationStateStore::Put::Stored ||
           put == tqllm::ConversationStateStore::Put::Replaced;
}

size_t FlashNextEngine::reclaim_idle_cached_slots(size_t fr, const std::function<size_t(size_t)> & short_now) {
    if (const size_t need = short_now(fr); need > 0u && mk_gpu_cache_bytes() > 0u) {
        (void) reclaim_mk_gpu_cache(need);
        fr = tqllm::device_free_bytes();
    }
    std::vector<tqllm::flashnext::IdleSlotOrder> candidates;
    for (size_t i = 0; i < slots_.size(); ++i)
        if (&slots_[i] != &S() && slots_[i].done_ && slots_[i].model_)
            candidates.push_back({i, slots_[i].last_used_});
    const std::vector<size_t> order = tqllm::flashnext::lru_idle_slot_order(std::move(candidates));
    int parked = 0, dropped = 0;
    bool stopped_unparkable = false;
    const size_t fr_before = fr;
    for (const size_t idx : order) {
        if (!short_now(fr)) break;
        SlotState & sl = slots_[idx];
        if (sharing() && sl.snap_ > 0) {
            if (!park_out(sl, true)) {
                stopped_unparkable = true;
                break;  // prefer shrinking banks over silently dropping a kept long conversation
            }
            ++parked;
        } else {
            ++dropped;
        }
        if (sl.model_) {
            ck(cudaDeviceSynchronize());
            ck(cudaGetLastError());
            sl.model_.reset();
        }
        sl.snap_ = sl.live_ = 0;
        sl.drop_alt(); sl.drop_grid(); sl.drop_block();
        sl.imgs_.clear(); sl.seq_.clear(); sl.held_seq_.clear(); sl.held_ = 0;
        ck(tqllm::trim_device_pool());
        fr = tqllm::device_free_bytes();
    }
    if (parked || dropped) {
        ++f_.cp->rt.kv_epoch;
        std::fprintf(stderr, "tqllm: a request needs more K/V: freed %.0f MB across %d idle slot(s) (%d parked, %d dropped)\n",
                     fr > fr_before ? (fr - fr_before) / 1048576.0 : 0.0, parked + dropped, parked, dropped);
    }
    if (stopped_unparkable)
        std::fprintf(stderr, "tqllm: host prompt park full; preferring expert bank shrink over dropping kept chat\n");
    return fr;
}

void FlashNextEngine::park_swap(const std::vector<uint32_t> & prompt, const std::vector<tqllm::ImageSpanKey> & cur_imgs, uint32_t count) {
    if (!park_) { static bool tried = false; if (tried) return; tried = true; park_init(); if (!park_) return; }
    const int own = reuse(S(), prompt, cur_imgs);
    uint64_t conv = 0;
    const int best = park_best(prompt, cur_imgs, S().cache_salt_, &conv);
    static const bool trace = tqllm::debug_on("park");
    if (trace) std::fprintf(stderr, "tqllm: park: slot %d (conv %llu, snap %d) own %d parked best %d (conv %llu)\n", cur_, (unsigned long long) S().conv_, S().snap_, own, best, (unsigned long long) conv);
    if (!conv || best <= own) {
        // own already includes alt_seq_ via reuse(), so !own means neither the snapshot nor alt_seq_ matches; check block/grid too.
        const bool keeps_slot = own || (S().model_ &&
            (reusable_prefix(S().block_seq_, S().block_imgs_, S().block_snap_, prompt, cur_imgs) > 0 ||
             reusable_prefix(S().grid_seq_, S().grid_imgs_, S().grid_snap_, prompt, cur_imgs) > 0));
        if (!own) park_out(!keeps_slot);
        return;
    }
    park_->protect(conv);  // the slot's own state, parked next, must not take this one's space
    park_out(true);
    auto b = park_->take(conv, S().cache_salt_);
    if (!b) { park_->release(conv); return; }
    const auto t0 = std::chrono::steady_clock::now();
    const size_t rows = tqllm::flashnext::cached_sequence_rows(prompt.size(), count, size_t(slot_context()));
    if (const auto why = import_into(S(), *b, rows, b.get()); !why.empty()) std::fprintf(stderr, "tqllm: prompt park: %s (the prompt prefills in full)\n", why.c_str());
    else if (trace) std::fprintf(stderr, "tqllm: park: resumed conv %llu at %d of %zu prompt tokens in %.0f ms\n", (unsigned long long) S().conv_, S().snap_,
                                 prompt.size(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

}  // namespace tqllm::flashnext

namespace tqllm::flashnext {

std::unique_ptr<StateBlob> FlashNextEngine::export_state_for(const std::vector<uint32_t> & prompt, const std::string & entity) {
    const auto lk = ep_lock();
    if (!sharing()) return nullptr;
    int best = 0, slot = -1;
    for (size_t s = 0; s < slots_.size(); ++s)
        if (!slots_[s].serving_ && !slots_[s].mk_guard_.active() && slots_[s].cache_salt_ == entity) {
            const int n = reuse(slots_[s], prompt);
            if (n > best) { best = n; slot = int(s); }
        }
    uint64_t conv = 0;
    const int parked = park_best(prompt, {}, entity, &conv);
    if (parked > best && conv) {  // a copy of the parked state (the parts are shared, read only); the park keeps it
        auto b = park_->take(conv, entity);
        if (!b) return nullptr;  // another entity's state
        auto copy = std::make_unique<StateBlob>(*b);
        park_note("lent", park_->put(std::move(*b)));
        return copy;
    }
    if (slot < 0) return nullptr;
    auto b = export_from(slots_[size_t(slot)]);
    if (b && !b->meta.conv) b->meta.conv = slots_[size_t(slot)].conv_;
    return b;
}

std::string FlashNextEngine::adopt_state(StateBlob blob) {
    const auto lk = ep_lock();
    if (!sharing()) return "conversation state adopt: needs --prompt-cache on";
    if (!park_) { park_init(); if (!park_) return "conversation state adopt: the prompt park is off (--prompt-park 0)"; }
    const int p = int(blob.meta.positions);
    if (p <= 0 || blob.meta.tokens.size() != size_t(p) + 1) return "conversation state adopt: tokens do not match the positions";
    if (!f_.cp) return "conversation state adopt: engine not initialized";
    if (const std::string err = fn_state_io_kv_error(kv_fmt(f_.cp.get())); !err.empty()) return "conversation state adopt: " + err;
    if (const auto why = layout_mismatch(blob.meta.layout, state_layout(p)); !why.empty()) return "conversation state adopt: " + why;
    blob.meta.conv = ++conv_clock_;  // conversation ids are per box: the owner's id stays with the owner (its ack names it)
    park_->set_byte_budget(std::max<size_t>(park_budget(), 1));  // a fetched state counts against the same budget
    const auto put = park_->put(std::move(blob));
    park_note("fetched", put);
    return put == ConversationStateStore::Put::Stored || put == ConversationStateStore::Put::Replaced ? std::string() : "conversation state adopt: the park has no room";
}

void FlashNextEngine::release_state(uint64_t conv) {
    const auto lk = ep_lock();
    if (!conv) return;
    if (park_) park_->evict(conv);
    // a slot that lent its kept state drops it too: one box holds a conversation's state, so a later turn finds the
    // newest one (fetched on) instead of resuming from this older, shorter prefix
    static const bool trace = tqllm::debug_on("park");
    for (size_t i = 0; i < slots_.size(); ++i) {
        auto & s = slots_[i];
        if (!s.serving_ && s.conv_ == conv) { if (trace) std::fprintf(stderr, "tqllm: park: released conv %llu from slot %zu\n", (unsigned long long) conv, i); s.snap_ = s.live_ = 0; s.seq_.clear(); s.imgs_.clear(); s.model_.reset(); s.conv_ = 0; }
    }
}

int FlashNextEngine::prepare_mk_begin(bool has_imgs) {
    if (!S().mk_guard_.active()) return 0;
    const int mk_pos = int(S().mk_guard_.injected_prefix_end());
    require(!has_imgs, "mongrel_kv_security_error: multimodal images cannot be combined with MHSP injection");
    require(S().model_ != nullptr && S().model_->position == mk_pos, "mongrel_kv_invalid: missing hydrated MHSP model state");
    require(S().model_->mtp_att.len == 0, "mongrel_kv_invalid: MHSP hydrated model must start with empty suffix MTP KV");
    // Opt-in native MTP speculative decoding on suffix-scoped MTP KV (single-slot, non-split, non-self-spec);
    // DFlash2-only, multi-slot, layer-split, self-spec, or drafts <= 0 fail closed to mk_no_spec_ = true.
    const int mk_drafts = (f_.drafts > 0 && S().req_drafts_ > 0) ? S().req_drafts_ : 0;
    const bool allow_mtp = tqllm::mhsp_prefill_uses_mtp(
        /*mk_active=*/true, f_.mtp_cache != nullptr, mk_drafts,
        f_.cp->run.self_spec, bool(f_.cp->run.split), slots_.size());
    S().mk_no_spec_ = !allow_mtp;
    S().mk_mtp_floor_ = 0;
    if (!allow_mtp) S().req_drafts_ = 0;
    return mk_pos;
}

void FlashNextEngine::bound_mk_mtp_cap(size_t suffix_len, size_t reply_reserve, int drafts) {
    if (!S().mk_guard_.active() || !S().model_) return;
    auto & m = *S().model_;
    require(!m.mtp_att.k && !m.mtp_att.v && !m.mtp_att.qsa,
            "mongrel_kv_invalid: MHSP hydrated model must start with unallocated suffix MTP KV");
    m.mtp_att.cap = tqllm::mhsp_mtp_capacity_rows(true, suffix_len, reply_reserve, drafts, m.kv_capacity);
}

void FlashNextEngine::record_mtp_diag() {
    if (!S().model_ || !f_.cp) return;
    const auto & m = *S().model_;
    f_.last_plan_diag_.trunk_kv_cap = m.kv_capacity;
    f_.last_plan_diag_.mtp_kv_cap = kv_cap(m.mtp_att, m.kv_capacity);
    const size_t mtp_row = size_t(f_.cp->attention_kvheads) * size_t(f_.cp->attention_dim) * sizeof(__nv_bfloat16);
    f_.last_plan_diag_.mtp_kv_alloc_rows = (m.mtp_att.k && mtp_row > 0u) ? int(m.mtp_att.k->bytes / mtp_row) : 0;
    f_.last_plan_diag_.mtp_qsa_cap = m.mtp_att.qsa ? m.mtp_att.qsa->max_cells() : 0;
}

void FlashNextEngine::assign_mk_ids(const std::vector<uint32_t> & prompt, std::vector<int> & ids) const {
    const auto & sl = slots_[size_t(cur_)];
    if (sl.mk_guard_.active()) {
        ids.clear();
        ids.reserve(sl.mk_tok_hist_.size() + prompt.size());
        for (uint32_t t : sl.mk_tok_hist_) ids.push_back(int(t));
        for (uint32_t t : prompt) ids.push_back(int(t));
    } else {
        ids.assign(prompt.begin(), prompt.end());
    }
}

}  // namespace tqllm::flashnext
