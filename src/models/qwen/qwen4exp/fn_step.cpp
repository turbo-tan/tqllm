// Flash-Next model step: host prep of a chunk, the per-layer pass over a chunk or a batched step, speculative accept.
#include "fn_model.hpp"
#include "debug.hpp"
#include <cstdio>
#include <cstring>

DecodeModel::HostPrep DecodeModel::prepare_host(const std::vector<int> & tokens) {
    HostPrep p; p.tokens = tokens; p.hist0 = history.size();
    std::vector<uint64_t> rows(tokens.begin(), tokens.end());
    p.embedding = cp.file("token_embd.weight").gather_rows("token_embd.weight", rows);
    // image rows: the encoder's embeddings in place of the placeholder's, and the PLE hash of the image token (the reference
    // hashes an embedding input as ple.image_token_id, or EOS when the file has none)
    std::vector<int> hashed;
    for (const auto & im : img_rows) {
        const int64_t b = std::max<int64_t>(im.at, int64_t(p.hist0)), e = std::min<int64_t>(im.at + im.n, int64_t(p.hist0 + tokens.size()));
        if (b >= e) continue;
        if (hashed.empty()) hashed = tokens;
        for (int64_t q = b; q < e; ++q) {
            const size_t i = size_t(q - int64_t(p.hist0));
            if (!img_emb.empty())
                std::memcpy(p.embedding.data() + i * size_t(h), img_emb.data() + (im.row0 + size_t(q - im.at)) * size_t(h), size_t(h) * sizeof(float));
            hashed[i] = c.ple.image ? c.ple.image : c.ple.eos;
        }
    }
    const auto ids = history.append_batch(hashed.empty() ? tokens : hashed);
    std::vector<uint64_t> ple_rows(ids.begin(), ids.end());
    if (cp.run.owns_ple(c)) p.ple = cp.file("per_layer_token_embd.weight").gather_rows("per_layer_token_embd.weight", ple_rows);
    return p;
}

void DecodeModel::prepare_next(std::vector<int> tokens) {
    prep_next_ = std::async(std::launch::async, [this, tokens = std::move(tokens)] { return prepare_host(tokens); });
}

// The chunk's host prep: the one started ahead (prep_next_) when it was made for these tokens. One made for other tokens
// (a caller that cut its chunks otherwise: fn_engine_prefill.cpp's turn chunks did, prompt_step_rows) is dropped with its
// PLE history append and the prep is made again, instead of failing the request (HTTP 500).
DecodeModel::HostPrep DecodeModel::take_prep(const std::vector<int> & tokens) {
    if (!prep_next_.valid()) return prepare_host(tokens);
    HostPrep p = prep_next_.get();
    if (p.tokens == tokens) return p;
    std::fprintf(stderr, "tqllm: prefill host prep was made for other tokens (%zu, not %zu at position %d): made again\n",
                 p.tokens.size(), tokens.size(), position);
    history.rollback(p.hist0);
    return prepare_host(tokens);
}

namespace {
template <typename T>
void capture_rows(const std::vector<int> * layers, __nv_bfloat16 * out, int64_t stride, int layer, const T * res, int n, int hc, int h) {
    if (!layers || !out) return;
    for (size_t i = 0; i < layers->size(); ++i)
        if ((*layers)[i] == layer) tqllm_cuda::hc_mean_bf16(res, n, hc, h, out + i * size_t(h), stride, nullptr);
}
// TQLLM_DEBUG=resdump:<file> (off by default): each non-speculative step() (a prompt chunk) writes the wide residual
// row of its last position after the embedding and after every trunk layer: int32 n, position, rows (layers + 1),
// width, then rows x width floats ([streams][hidden] each). The file is rewritten by every such step; the first
// token's logits go to <file>.logits (fn_engine_prefill.cpp). For computing directions (tqserve --ablate, fn_ablate.hpp).
struct ResDump {
    const char * path = tqllm::debug_cstr("resdump");
    std::vector<float> rows; int width = 0;
    bool on() const { return path && *path; }
    void begin(int w, int layers) { width = w; rows.assign(size_t(layers + 1) * size_t(w), 0.f); }
    void take(int row, const float * dev) { ck(cudaMemcpy(rows.data() + size_t(row) * width, dev, size_t(width) * sizeof(float), cudaMemcpyDeviceToHost)); }
    void take(int row, const __nv_bfloat16 * dev) {
        std::vector<__nv_bfloat16> b(static_cast<size_t>(width)); ck(cudaMemcpy(b.data(), dev, b.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (int j = 0; j < width; ++j) rows[size_t(row) * width + size_t(j)] = __bfloat162float(b[size_t(j)]);
    }
    void write(int n, int position) const {
        FILE * f = std::fopen(path, "wb"); if (!f) return;
        const int32_t hdr[4] = {n, position, int32_t(rows.size() / size_t(width)), width};
        std::fwrite(hdr, 4, 4, f); std::fwrite(rows.data(), 4, rows.size(), f); std::fclose(f);
    }
};
ResDump & resdump() { static ResDump d; return d; }
}  // namespace
void DecodeModel::capture(int layer, const float * res, int n) { capture_rows(cap_layers, cap_out, cap_stride, layer, res, n, c.hc, h); }
void DecodeModel::capture(int layer, const __nv_bfloat16 * res, int n) { capture_rows(cap_layers, cap_out, cap_stride, layer, res, n, c.hc, h); }

std::unique_ptr<Device<float>> DecodeModel::step(const std::vector<int> & tokens, const std::vector<int> * next, HostPrep * prepared) {
    const int n = int(tokens.size());
    if (g_arena) g_arena->used = 0;
    const auto t_step0 = std::chrono::steady_clock::now();
    HostPrep prep = prepared ? std::move(*prepared) : take_prep(tokens);
    if (next && !next->empty()) prepare_next(*next);
    spec_pos0 = position; spec_n = n; spec_hist0 = prep.hist0;
    ResDump & dump = resdump(); const bool dumping = dump.on() && !spec;
    const int sparse_from = std::max(2048, cp.run.qsa_from);
    static std::set<std::pair<const void *, int>> full_warmed;
    // Static full-step CUDA graph: 1 graph across all trunk layers + output HC norm/mix (zero per-layer capture/update).
    if (n >= 1 && n <= FullStepGraphs::kMaxN && g_arena && !g_persistent && !cp.rt.hot_map && !cp.run.small_card &&
        !cp.run.split && !keep_embeddings && !dumping && !(cap_layers && cap_out) &&
        position > 0 && position + n <= kv_capacity &&
        !full_warmed.insert({&cp, n > 1 ? 2 : 1}).second) {
        if (full_graphs.epoch != cp.rt.bank_epoch || full_graphs.arena_base != g_arena->base) { full_graphs.clear(); full_graphs.epoch = cp.rt.bank_epoch; full_graphs.arena_base = g_arena->base; }
        bool ok = true;
        int rec0 = -1;
        std::vector<int> slot_tmp;
        for (int l = 0; l < c.layers && ok; ++l) {
            if (!experts.full_bank(l, slot_tmp) || !tqllm::flashnext::device_maps(n, c.topk, experts.slots(l), c.experts, spec)) { ok = false; break; }
            const Mat mg = experts.bank_mat(l, 0), mu = experts.bank_mat(l, 1), md = experts.bank_mat(l, 2);
            if (!mg.fmt->has_expert_matvec() || !mu.fmt->has_expert_matvec() || !md.fmt->has_expert_matvec()) { ok = false; break; }
            if (!c.compress_ratios[l]) {
                if (rec0 < 0) rec0 = l;
                if (!rec[l].state || !rec[l].state2 || !rec[l].history || !rec[l].history2) ok = false;
            } else {
                if (!att[l].k || !att[l].v || att[l].k->any_host() || att[l].v->any_host() || att[l].len != position) ok = false;
                if (ok && cp.has_tensor("blk." + std::to_string(l) + ".indexer.k_proj.weight") && !att[l].qsa) ok = false;
                if (ok && att[l].qsa && position + n > sparse_from && !tqllm_cuda::qsa_tc_ok(cp.attention_heads, cp.attention_kvheads, cp.attention_dim)) ok = false;
            }
        }
        if (cp.run.owns_ple(c)) for (int pl : c.ple_layers) if (!ple_past[pl]) ok = false;
        if (ok) {
            for (int l = 0; l < c.layers; ++l)
                if (c.compress_ratios[l] && att[l].qsa && att[l].qsa->size() > position) att[l].qsa->truncate(position);
            int pos_bucket = 512;
            while (pos_bucket < position + n && pos_bucket < kv_capacity) pos_bucket <<= 1;
            pos_bucket = std::min(pos_bucket, kv_capacity);
            if (position + n > sparse_from && kv_capacity <= 32768) pos_bucket = std::min(kv_capacity, std::max(pos_bucket, 16384));
            // Keep sparse vs dense topology split cleanly at sparse_from
            const int mode_tag = (position + n > sparse_from ? 1 : 0);
            const std::tuple<int, int, uintptr_t, uintptr_t> gkey{
                n, (pos_bucket << 2) | (mode_tag << 1) | (spec ? 1 : 0),
                rec0 >= 0 ? uintptr_t(rec[rec0].state->p) : uintptr_t(0),
                rec0 >= 0 ? uintptr_t(rec[rec0].history->p) : uintptr_t(0)};
            auto it = full_graphs.execs.find(gkey);
            if (it != full_graphs.execs.end()) {
                ck(cudaMemcpyAsync(full_graphs.de->p, prep.embedding.data(), size_t(n) * h * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
                if (!prep.ple.empty())
                    ck(cudaMemcpyAsync(full_graphs.dp->p, prep.ple.data(), prep.ple.size() * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
                *full_graphs.h_pos = position;
                ck(cudaMemcpyAsync(full_graphs.dpos->p, full_graphs.h_pos, sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
                ck(cudaGraphLaunch(it->second, cudaStreamPerThread));
                if (spec) {
                    if (res_keep->count < size_t(n) * width) { PersistentAlloc keep; res_keep = std::make_unique<Device<float>>(size_t(n) * width); }
                    ck(cudaMemcpyAsync(res_keep->p, pingpong[(c.layers - 1) & 1]->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
                }
                for (int l = 0; l < c.layers; ++l) {
                    if (!c.compress_ratios[l]) {
                        std::swap(rec[l].history, rec[l].history2);
                        std::swap(rec[l].state, rec[l].state2);
                        rec[l].last_n = n;
                    } else {
                        att[l].len += n;
                        if (att[l].qsa) att[l].qsa->advance_dpos(n);
                    }
                }
                position += n;
                return std::make_unique<Device<float>>(Device<float>::View{}, full_graphs.out->p, size_t(n) * h);
            }
            {
                PersistentAlloc keep;
                if (!full_graphs.de) full_graphs.de = std::make_unique<Device<float>>(size_t(FullStepGraphs::kMaxN) * h);
                if (!full_graphs.dp) full_graphs.dp = std::make_unique<Device<float>>(size_t(FullStepGraphs::kMaxN) * h);
                if (!full_graphs.out) full_graphs.out = std::make_unique<Device<float>>(size_t(FullStepGraphs::kMaxN) * h);
                if (!full_graphs.res0) full_graphs.res0 = std::make_unique<Device<float>>(size_t(FullStepGraphs::kMaxN) * width);
                if (!full_graphs.dpos) full_graphs.dpos = std::make_unique<Device<int>>(1);
                if (!full_graphs.h_pos) ck(cudaHostAlloc(&full_graphs.h_pos, sizeof(int), cudaHostAllocDefault));
                for (int p = 0; p < 2; ++p)
                    if (!pingpong[p] || pingpong[p]->count < size_t(FullStepGraphs::kMaxN) * width)
                        pingpong[p] = std::make_unique<Device<float>>(size_t(FullStepGraphs::kMaxN) * width);
                if (res_keep->count < size_t(FullStepGraphs::kMaxN) * width)
                    res_keep = std::make_unique<Device<float>>(size_t(FullStepGraphs::kMaxN) * width);
                for (int l = 0; l < c.layers; ++l) {
                    if (c.compress_ratios[l] && att[l].qsa) att[l].qsa->reserve_dpos(FullStepGraphs::kMaxN, cudaStreamPerThread);
                    if (!c.compress_ratios[l] && spec && n > 1) {
                        auto & r = rec[l];
                        const int kh = cp.key_heads, vh = cp.value_heads, sd = cp.state_dim, ch = (2 * kh + vh) * sd;
                        auto grow = [](std::unique_ptr<Device<float>> & d, size_t cnt) { if (!d || d->count < cnt) d = std::make_unique<Device<float>>(cnt); };
                        grow(r.old_history, r.history->count);
                        grow(r.qkv_saved, size_t(FullStepGraphs::kMaxN) * ch);
                        grow(r.conv_saved, size_t(FullStepGraphs::kMaxN) * ch);
                        grow(r.a_saved, size_t(FullStepGraphs::kMaxN) * vh);
                        grow(r.b_saved, size_t(FullStepGraphs::kMaxN) * vh);
                        grow(r.replay_out, size_t(FullStepGraphs::kMaxN) * vh * sd);
                    }
                }
                if (position + n > sparse_from) {
                    const int qb = FullStepGraphs::kMaxN;
                    if (!full_graphs.qsa_batch || full_graphs.qsa_batch->max_queries < qb || full_graphs.qsa_batch->max_blocks < (kv_capacity + 3) / 4 || !full_graphs.qsa_batch->lean) {
                        full_graphs.qsa_batch.reset();
                        full_graphs.qsa_batch = std::make_unique<tqllm_cuda::QsaBatchScratch>(qb, kv_capacity, 4, 2048);
                    }
                    if (!full_graphs.qsa_batch->lean) ok = false;
                }
                for (int pl : c.ple_layers) if (spec && ple_past[pl]) {
                    if (!ple_old[pl]) ple_old[pl] = std::make_unique<Device<float>>(ple_past[pl]->count);
                    if (!ple_saved[pl] || ple_saved[pl]->count < size_t(FullStepGraphs::kMaxN) * width)
                        ple_saved[pl] = std::make_unique<Device<float>>(size_t(FullStepGraphs::kMaxN) * width);
                }
            }
            if (ok) {
            ck(cudaMemcpyAsync(full_graphs.de->p, prep.embedding.data(), size_t(n) * h * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
            if (!prep.ple.empty())
                ck(cudaMemcpyAsync(full_graphs.dp->p, prep.ple.data(), prep.ple.size() * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
            *full_graphs.h_pos = position;
            ck(cudaMemcpyAsync(full_graphs.dpos->p, full_graphs.h_pos, sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
            std::vector<int> saved_len(c.layers, 0), saved_qsa(c.layers, 0), saved_lastn(c.layers, 0);
            std::vector<bool> swapped(c.layers, false);
            for (int l = 0; l < c.layers; ++l) {
                saved_len[l] = att[l].len;
                saved_qsa[l] = att[l].qsa ? att[l].qsa->size() : 0;
                saved_lastn[l] = rec[l].last_n;
            }
            try {
                ck(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
                auto residual = std::make_unique<Device<float>>(Device<float>::View{}, full_graphs.res0->p, size_t(width) * n);
                tqllm_cuda::hc_init(full_graphs.de->p, residual->p, h, c.hc, n, nullptr);
                const size_t base = g_arena->used;
                for (int layer = 0; layer < c.layers; ++layer) {
                    auto & pp = pingpong[layer & 1];
                    layer_forward_step(layer, residual, n, prep.ple.empty() ? nullptr : full_graphs.dp->p, nullptr, experts, nullptr, nullptr, true, full_graphs.dpos->p, pos_bucket, pp->p, full_graphs.qsa_batch.get());
                    if (!c.compress_ratios[layer]) swapped[layer] = true;
                    g_arena->used = base;
                }
                Device<float> norm(size_t(width) * n);
                tqllm_cuda::hc_norm(residual->p, cp.dense_device("output_hc_norm.weight"), norm.p, h, c.hc, n, float(cp.epsilon), nullptr);
                mix_device(cp, "output_hc_", norm.p, n, full_graphs.out->p, nullptr);
                cudaGraph_t cg = nullptr;
                ck(cudaStreamEndCapture(cudaStreamPerThread, &cg));
                cudaGraphExec_t exec = nullptr;
                ck(cudaGraphInstantiate(&exec, cg, 0));
                ck(cudaGraphDestroy(cg));
                full_graphs.execs[gkey] = exec;
                if (tqllm::debug_on("graphs"))
                    std::fprintf(stderr, "tqllm: captured static full-step graph n=%d bucket=%d (total %zu)\n", n, pos_bucket, full_graphs.execs.size());
                ck(cudaGraphLaunch(exec, cudaStreamPerThread));
                if (spec) {
                    if (res_keep->count < size_t(n) * width) { PersistentAlloc keep; res_keep = std::make_unique<Device<float>>(size_t(n) * width); }
                    ck(cudaMemcpyAsync(res_keep->p, pingpong[(c.layers - 1) & 1]->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
                }
                position += n;
                return std::make_unique<Device<float>>(Device<float>::View{}, full_graphs.out->p, size_t(n) * h);
            } catch (const std::exception & e) {
                cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(cudaStreamPerThread, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
                    cudaGraph_t cg = nullptr; (void) cudaStreamEndCapture(cudaStreamPerThread, &cg);
                    if (cg) cudaGraphDestroy(cg);
                }
                cudaGetLastError();
                for (int l = 0; l < c.layers; ++l) {
                    if (swapped[l]) { std::swap(rec[l].history, rec[l].history2); std::swap(rec[l].state, rec[l].state2); rec[l].last_n = saved_lastn[l]; }
                    att[l].len = saved_len[l];
                    if (att[l].qsa && att[l].qsa->size() != saved_qsa[l]) att[l].qsa->truncate(saved_qsa[l]);
                }
                if (g_arena) g_arena->used = 0;
                static int fg_log = 0;
                if (fg_log++ < 4) std::fprintf(stderr, "tqllm: full-step graph capture fell back (%s)\n", e.what());
            }
            }
        }
    }
    Device<float> de(prep.embedding.size()); de.put(prep.embedding);
    std::future<void> emb_copy;  // joined before prep goes out of scope
    if (keep_embeddings) emb_copy = std::async(std::launch::async, [dst = prompt_emb.p.get() + size_t(position) * h, &prep] {
        std::memcpy(dst, prep.embedding.data(), prep.embedding.size() * sizeof(float)); });
    auto residual = std::make_unique<Device<float>>(size_t(width) * n);
    tqllm_cuda::hc_init(de.p, residual->p, h, c.hc, n, nullptr);
    if (dumping) { dump.begin(width, c.layers); dump.take(0, residual->p + size_t(n - 1) * width); }
    Device<float> dp(prep.ple.size()); dp.put(prep.ple);
    if (kPrefillLog && n >= 256) std::fprintf(stderr, "tqllm: prefill chunk host prep (embedding + PLE) %.0f ms\n",
                                                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count());
    // prefill: hand back each layer's scratch; the residual moves through two persistent buffers (speculative steps keep
    // their per-layer rollback state in the arena, so they keep one arena span per step)
    // prefill chunks of lm_min+ tokens run layer by layer over the whole
    // chunk (routed experts copied once per layer, prefill_layer); the residual stays in res_keep, updated in place
    constexpr bool layer_major = true;
    constexpr int lm_min = 256;  // tokens from which a prefill chunk runs layer-major
    if (!cp.rt.hot_map && layer_major && !spec && n >= lm_min && g_arena) {
        if (res_keep->count < size_t(n) * width) { PersistentAlloc keep; res_keep.reset(); res_keep = std::make_unique<Device<float>>(size_t(n) * width); }
        ck(cudaMemcpyAsync(res_keep->p, residual->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        residual.reset(); const size_t base = g_arena->used;
        // BF16 wide rows through the layers when every layer takes the FP16 row-scale path (8-bit mixers; numeric), back to fp32
        // for the head, the MTP catch-up and the host copy
        const int sub = std::max(16, cp.rt.sub_req > 0 ? std::min(cp.run.tune.sub, cp.rt.sub_req) : cp.run.tune.sub);
        if (prefill_wide_bf16(std::min(sub, n))) {
            if (!res_keep_b || res_keep_b->count < size_t(n) * width) { PersistentAlloc keep; res_keep_b.reset(); res_keep_b = std::make_unique<Device<__nv_bfloat16>>(size_t(n) * width); }
            tqllm_cuda::wide_pack(res_keep->p, res_keep_b->p, int64_t(n) * width, nullptr);
            trunk_layers([&](int layer) { prefill_layer(layer, nullptr, n, dp.p, experts, nullptr, res_keep_b->p); capture(layer, res_keep_b->p, n); g_arena->used = base;
                                         if (dumping) dump.take(layer + 1, res_keep_b->p + size_t(n - 1) * width); },
                         [&] { return static_cast<void *>(res_keep_b->p); }, size_t(n) * width * sizeof(__nv_bfloat16), n);
            tqllm_cuda::wide_unpack(res_keep_b->p, res_keep->p, int64_t(n) * width, nullptr);
        } else
        trunk_layers([&](int layer) { prefill_layer(layer, res_keep->p, n, dp.p, experts); capture(layer, res_keep->p, n); g_arena->used = base;
                                     if (dumping) dump.take(layer + 1, res_keep->p + size_t(n - 1) * width); },
                     [&] { return static_cast<void *>(res_keep->p); }, size_t(n) * width * sizeof(float), n);
        if (dumping) dump.write(n, position + n);
        position += n;
        Device<float> norm(size_t(width) * n);
        tqllm_cuda::hc_norm(res_keep->p, cp.dense_device("output_hc_norm.weight"), norm.p, h, c.hc, n, float(cp.epsilon), nullptr);
        auto out = std::make_unique<Device<float>>(size_t(h) * n);
        mix_device(cp, "output_hc_", norm.p, n, out->p, nullptr);
        return out;
    }
    const bool layer_reset = g_arena && !spec;
    const size_t base = g_arena ? g_arena->used : 0;
    trunk_layers([&](int layer) {
        layer_forward(layer, residual, n, dp.p, nullptr, experts);
        capture(layer, residual->p, n);
        if (dumping) dump.take(layer + 1, residual->p + size_t(n - 1) * width);
        if (!layer_reset) return;
        auto & pp = pingpong[layer & 1];
        if (!pp || pp->count < size_t(n) * width) { PersistentAlloc keep; pp = std::make_unique<Device<float>>(size_t(n) * width); }
        ck(cudaMemcpyAsync(pp->p, residual->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        residual = std::make_unique<Device<float>>(Device<float>::View{}, pp->p, size_t(n) * width);
        g_arena->used = base;
    }, [&] { return static_cast<void *>(residual->p); }, size_t(n) * width * sizeof(float), n);
    if (dumping) dump.write(n, position + n);
    position += n;
    if (res_keep->count < size_t(n) * width) { PersistentAlloc keep; res_keep = std::make_unique<Device<float>>(size_t(n) * width); }
    ck(cudaMemcpyAsync(res_keep->p, residual->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
    Device<float> norm(size_t(width) * n);
    tqllm_cuda::hc_norm(residual->p, cp.dense_device("output_hc_norm.weight"), norm.p, h, c.hc, n, float(cp.epsilon), nullptr);
    auto out = std::make_unique<Device<float>>(size_t(h) * n);
    mix_device(cp, "output_hc_", norm.p, n, out->p, nullptr);
    return out;
}

void DecodeModel::step_outer(const std::vector<std::vector<int>> & chunks, const std::function<void(size_t, const Device<float> &)> & done) {
    require(!chunks.empty() && g_arena && !spec && !cp.rt.hot_map && !cp.run.split && !(cap_layers && cap_out), "layer-outer prefill: unsupported setup");
    const int sub = std::max(16, cp.rt.sub_req > 0 ? std::min(cp.run.tune.sub, cp.rt.sub_req) : cp.run.tune.sub);
    struct Chunk { int n = 0, pos = 0; bool bf16 = false; std::unique_ptr<Device<float>> wide, ple; std::unique_ptr<Device<__nv_bfloat16>> wide_b; };
    std::vector<Chunk> ck_(chunks.size());
    // host prep in prompt order (the PLE history), each chunk's wide rows built as step() builds them
    for (size_t i = 0; i < chunks.size(); ++i) {
        const auto & tokens = chunks[i]; auto & k = ck_[i]; k.n = int(tokens.size()); k.pos = position;
        require(k.n >= 256, "layer-outer prefill: a chunk below 256 tokens");
        if (g_arena) g_arena->used = 0;
        HostPrep prep = take_prep(tokens);  // the first chunk's started ahead (spec_begin), the others' made here
        spec_pos0 = position; spec_n = k.n; spec_hist0 = prep.hist0;
        if (keep_embeddings) std::memcpy(prompt_emb.p.get() + size_t(position) * h, prep.embedding.data(), prep.embedding.size() * sizeof(float));
        PersistentAlloc keep;
        Device<float> de(prep.embedding.size()); de.put(prep.embedding);
        k.wide = std::make_unique<Device<float>>(size_t(width) * k.n);
        tqllm_cuda::hc_init(de.p, k.wide->p, h, c.hc, k.n, nullptr);
        k.ple = std::make_unique<Device<float>>(prep.ple.size()); k.ple->put(prep.ple);
        k.bf16 = prefill_wide_bf16(std::min(sub, k.n));
        if (k.bf16) {
            k.wide_b = std::make_unique<Device<__nv_bfloat16>>(size_t(k.n) * width);
            tqllm_cuda::wide_pack(k.wide->p, k.wide_b->p, int64_t(k.n) * width, nullptr);
            ck(cudaDeviceSynchronize()); k.wide.reset();
        }
        position += k.n;
    }
    const int end = position;
    struct Outer { PrefillStage & st; Outer(PrefillStage & s) : st(s) { st.outer = true; }
                   ~Outer() { try { if (st.pre.valid()) st.pre.get(); } catch (...) {} st.pre_layer = -1; st.outer = false; st.ring_layer = -1; } } outer_mode{stage()};
    if (g_arena) g_arena->used = 0;
    const size_t base = g_arena->used;
    for (int layer = 0; layer < c.layers; ++layer)
        for (size_t i = 0; i < ck_.size(); ++i) {
            auto & k = ck_[i]; position = k.pos;
            pf_hold_next = i + 1 < ck_.size();
            // the next layer's missing experts are read from the drive while this layer's chunks compute (after its first
            // chunk on layer 0: the staging and ring exist from then on)
            if (layer + 1 < c.layers && i == (layer == 0 ? 1 : 0) && experts.host_tier()) stage_prefetch(stage(), experts, layer + 1);
            if (i > 0) stage_restart(stage(), experts, layer);
            if (k.bf16) prefill_layer(layer, nullptr, k.n, k.ple->p, experts, nullptr, k.wide_b->p);
            else prefill_layer(layer, k.wide->p, k.n, k.ple->p, experts);
            g_arena->used = base;
        }
    pf_hold_next = false; position = end;
    { auto & st = stage(); if (st.pre.valid()) st.pre.get(); }
    for (size_t i = 0; i < ck_.size(); ++i) {
        auto & k = ck_[i];
        if (res_keep->count < size_t(k.n) * width) { PersistentAlloc keep; res_keep.reset(); res_keep = std::make_unique<Device<float>>(size_t(k.n) * width); }
        if (k.bf16) tqllm_cuda::wide_unpack(k.wide_b->p, res_keep->p, int64_t(k.n) * width, nullptr);
        else ck(cudaMemcpyAsync(res_keep->p, k.wide->p, size_t(k.n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        k.wide.reset(); k.wide_b.reset(); k.ple.reset();
        if (g_arena) g_arena->used = 0;
        Device<float> norm(size_t(width) * k.n);
        tqllm_cuda::hc_norm(res_keep->p, cp.dense_device("output_hc_norm.weight"), norm.p, h, c.hc, k.n, float(cp.epsilon), nullptr);
        Device<float> out(size_t(h) * k.n);
        mix_device(cp, "output_hc_", norm.p, k.n, out.p, nullptr);
        done(i, out);
    }
}

std::unique_ptr<Device<float>> DecodeModel::step_multi(const std::vector<DecodeModel *> & ms, const std::vector<std::vector<int>> & toks) {
    if (g_arena) g_arena->used = 0;
    std::vector<Seg> segs; std::vector<uint64_t> rows, ple_rows; int n = 0;
    for (size_t i = 0; i < ms.size(); ++i) {
        DecodeModel & m = *ms[i]; const int nn = int(toks[i].size());
        m.spec_pos0 = m.position; m.spec_n = nn; m.spec_hist0 = m.history.size();
        segs.push_back({&m, n, nn}); n += nn;
        rows.insert(rows.end(), toks[i].begin(), toks[i].end());
        const auto ids = m.history.append_batch(toks[i]); ple_rows.insert(ple_rows.end(), ids.begin(), ids.end());
    }
    const auto embedding = cp.file("token_embd.weight").gather_rows("token_embd.weight", rows);
    Device<float> de(embedding.size()); de.put(embedding);
    auto residual = std::make_unique<Device<float>>(size_t(width) * n);
    tqllm_cuda::hc_init(de.p, residual->p, h, c.hc, n, nullptr);
    std::vector<float> ple;
    if (cp.run.owns_ple(c)) ple = cp.file("per_layer_token_embd.weight").gather_rows("per_layer_token_embd.weight", ple_rows);
    Device<float> dp(ple.size()); dp.put(ple);
    trunk_layers([&](int layer) { layer_forward(layer, residual, n, dp.p, nullptr, experts, &segs); },
                 [&] { return static_cast<void *>(residual->p); }, size_t(n) * width * sizeof(float), n);
    for (const auto & sg : segs) {
        DecodeModel & m = *sg.m; m.position += sg.n;
        if (m.res_keep->count < size_t(sg.n) * width) { PersistentAlloc keep; m.res_keep = std::make_unique<Device<float>>(size_t(sg.n) * width); }
        ck(cudaMemcpyAsync(m.res_keep->p, residual->p + size_t(sg.off) * width, size_t(sg.n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
    }
    Device<float> norm(size_t(width) * n);
    tqllm_cuda::hc_norm(residual->p, cp.dense_device("output_hc_norm.weight"), norm.p, h, c.hc, n, float(cp.epsilon), nullptr);
    auto out = std::make_unique<Device<float>>(size_t(h) * n);
    mix_device(cp, "output_hc_", norm.p, n, out->p, nullptr);
    return out;
}

void DecodeModel::accept(int m) {
    const int n = spec_n;
    if (m >= n) return;
    require(spec && m >= 1, "accept: speculative state was not recorded");
    for (int layer = 0; layer < c.layers; ++layer) {
        auto & r = rec[layer];
        if (r.state && r.conv_saved) {
            const size_t ch = size_t(r.channels), taps1 = r.history->count / ch;  // (the saved buffers may be sized for a wider step)
            // rerun the same recurrence for m tokens from the pre-block state (bit-identical to a per-token state)
            tqllm_cuda::fn_gdn(r.conv_saved->p, r.a_saved->p, r.b_saved->p, r.neg_a, r.bias, r.state2->p, r.state->p,
                               r.replay_out->p, r.kh, r.vh, r.dim, m, r.eps, nullptr);
            for (size_t j = 0; j < taps1; ++j) {  // history = last taps-1 rows of (old history ++ block inputs[0..m))
                const size_t row = size_t(m) + j;
                const float * src = row < taps1 ? r.old_history->p + row * ch : r.qkv_saved->p + (row - taps1) * ch;
                ck(cudaMemcpyAsync(r.history->p + j * ch, src, ch * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
            }
        }
        if (ple_past[layer] && ple_saved[layer]) {
            const size_t hist_rows = ple_past[layer]->count / size_t(width);
            for (size_t j = 0; j < hist_rows; ++j) {
                const size_t row = size_t(m) + j;
                const float * src = row < hist_rows ? ple_old[layer]->p + row * width : ple_saved[layer]->p + (row - hist_rows) * width;
                ck(cudaMemcpyAsync(ple_past[layer]->p + j * width, src, size_t(width) * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
            }
        }
        if (layer < int(att.size()) && att[layer].k) att[layer].len = spec_pos0 + m;
    }
    history.rollback(spec_hist0 + size_t(m));
    position = spec_pos0 + m;
}

void DecodeModel::accept_multi(const std::vector<std::pair<DecodeModel *, int>> & accepts) {
    std::vector<std::pair<DecodeModel *, int>> back;  // sequences that keep fewer tokens than their block
    for (const auto & [d, m] : accepts) if (m < d->spec_n) { require(d->spec && m >= 1, "accept: speculative state was not recorded"); back.push_back({d, m}); }
    if (back.size() < 2 || back.size() > size_t(tqllm_cuda::GdnSeqs::kMax)) { for (const auto & [d, m] : accepts) d->accept(m); return; }
    const DecodeModel & d0 = *back[0].first;
    const int layers = d0.c.layers;
    int rows = 0; for (const auto & [d, m] : back) rows += m;
    // GDN replay inputs: per layer the first m rows of each sequence's saved conv / a / b, gathered contiguously
    std::vector<size_t> base(size_t(layers), SIZE_MAX); size_t ws = 0, out = 0;
    for (int l = 0; l < layers; ++l) {
        int have = 0; for (const auto & [d, m] : back) have += d->rec[size_t(l)].state && d->rec[size_t(l)].conv_saved;
        if (have && have < int(back.size())) { for (const auto & [d, m] : accepts) d->accept(m); return; }
        if (!have) continue;
        const auto & r = d0.rec[size_t(l)];
        base[size_t(l)] = ws; ws += size_t(rows) * (size_t(r.channels) + 2 * size_t(r.vh)); out = std::max(out, size_t(rows) * r.vh * r.dim);
    }
    Device<float> gathered(std::max<size_t>(ws, 1)), replay(std::max<size_t>(out, 1));
    std::vector<tqllm_cuda::ScatterItem> items;
    auto copy = [&](const float * src, float * dst, size_t count) {
        items.push_back({reinterpret_cast<const char *>(src), reinterpret_cast<char *>(dst), count * sizeof(float)});
    };
    for (int l = 0; l < layers; ++l) {
        int off = 0;
        for (const auto & [d, m] : back) {
            auto & r = d->rec[size_t(l)];
            if (r.state && r.conv_saved) {
                const size_t ch = size_t(r.channels), taps1 = r.history->count / ch;
                if (base[size_t(l)] != SIZE_MAX) {
                    float * cx = gathered.p + base[size_t(l)], * ca = cx + size_t(rows) * ch, * cb = ca + size_t(rows) * r.vh;
                    copy(r.conv_saved->p, cx + size_t(off) * ch, size_t(m) * ch);
                    copy(r.a_saved->p, ca + size_t(off) * r.vh, size_t(m) * r.vh);
                    copy(r.b_saved->p, cb + size_t(off) * r.vh, size_t(m) * r.vh);
                }
                for (size_t j = 0; j < taps1; ++j) {  // history = last taps-1 rows of (old history ++ block inputs[0..m))
                    const size_t row = size_t(m) + j;
                    copy(row < taps1 ? r.old_history->p + row * ch : r.qkv_saved->p + (row - taps1) * ch, r.history->p + j * ch, ch);
                }
            }
            if (d->ple_past[size_t(l)] && d->ple_saved[size_t(l)]) {
                const size_t w = size_t(d->width), hist_rows = d->ple_past[size_t(l)]->count / w;
                for (size_t j = 0; j < hist_rows; ++j) {
                    const size_t row = size_t(m) + j;
                    copy(row < hist_rows ? d->ple_old[size_t(l)]->p + row * w : d->ple_saved[size_t(l)]->p + (row - hist_rows) * w, d->ple_past[size_t(l)]->p + j * w, w);
                }
            }
            off += m;
        }
    }
    tqllm_cuda::scatter_copy(items.data(), int(items.size()), nullptr);
    for (int l = 0; l < layers; ++l) {
        if (base[size_t(l)] != SIZE_MAX) {
            const auto & r = d0.rec[size_t(l)];
            const size_t ch = size_t(r.channels);
            const float * cx = gathered.p + base[size_t(l)], * ca = cx + size_t(rows) * ch, * cb = ca + size_t(rows) * r.vh;
            tqllm_cuda::GdnSeqs seqs; int off = 0;
            for (const auto & [d, m] : back) {
                auto & rq = d->rec[size_t(l)];
                seqs.off[seqs.count] = off; seqs.n[seqs.count] = m; seqs.state[seqs.count] = rq.state2->p; seqs.next[seqs.count] = rq.state->p; ++seqs.count; off += m;
            }
            // rerun the same recurrence for m tokens from the pre-block state (bit-identical to fn_gdn per sequence)
            tqllm_cuda::fn_gdn_multi(cx, ca, cb, r.neg_a, r.bias, seqs, replay.p, r.kh, r.vh, r.dim, r.eps, nullptr);
        }
        for (const auto & [d, m] : back) if (l < int(d->att.size()) && d->att[size_t(l)].k) d->att[size_t(l)].len = d->spec_pos0 + m;
    }
    for (const auto & [d, m] : back) { d->history.rollback(d->spec_hist0 + size_t(m)); d->position = d->spec_pos0 + m; }
}
