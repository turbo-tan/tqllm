// Flash-Next model step: host prep of a chunk, the per-layer pass over a chunk or a batched step, speculative accept.
#include "fn_model.hpp"
#include "debug.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>

DecodeModel::HostPrep DecodeModel::prepare_host(const std::vector<int> & tokens, const std::vector<int> * parents) {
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
    const std::vector<int> & hist_tokens = hashed.empty() ? tokens : hashed;
    const auto ids = parents ? history.append_tree(hist_tokens, *parents) : history.append_batch(hist_tokens);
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
void capture_rows(const std::vector<int> * layers, __nv_bfloat16 * out, int64_t stride, int cap_skip, int layer, const T * res, int n, int hc, int h) {
    if (!layers || !out) return;
    const int skip = std::max(0, cap_skip);
    if (skip >= n) return;
    for (size_t i = 0; i < layers->size(); ++i)
        if ((*layers)[i] == layer)
            tqllm_cuda::hc_mean_bf16(res + size_t(skip) * size_t(hc) * size_t(h), n - skip, hc, h, out + i * size_t(h), stride, nullptr);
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
void DecodeModel::capture(int layer, const float * res, int n) { if (!cap_next_attn_mix) capture_rows(cap_layers, cap_out, cap_stride, cap_skip, layer, res, n, c.hc, h); }
void DecodeModel::capture(int layer, const __nv_bfloat16 * res, int n) { if (!cap_next_attn_mix) capture_rows(cap_layers, cap_out, cap_stride, cap_skip, layer, res, n, c.hc, h); }

namespace {
std::unique_ptr<Device<float>> step_impl(DecodeModel & self, const std::vector<int> & tokens, const std::vector<int> * next,
                                         const std::vector<int> & parents, const std::vector<int> & depths,
                                         DecodeModel::HostPrep * prepared = nullptr, bool greedy_head = false,
                                         int run_passes = -1);
void accept_impl(DecodeModel & self, int m, bool force_replay, bool append_qsa = false, cudaStream_t st = cudaStreamPerThread);
}  // namespace

std::unique_ptr<Device<float>> DecodeModel::step(const std::vector<int> & tokens, const std::vector<int> * next,
                                                 HostPrep * prepared, bool greedy_head, int run_passes) {
    return step_impl(*this, tokens, next, {}, {}, prepared, greedy_head, run_passes);
}

std::unique_ptr<Device<float>> DecodeModel::step_tree(const std::vector<int> & tokens, const std::vector<int> & parents,
                                                      const std::vector<int> & depths) {
    require(parents.size() == tokens.size() && depths.size() == tokens.size(), "step_tree: mismatched vector lengths");
    require(!tokens.empty() && int(tokens.size()) <= FullStepGraphs::kMaxN, "step_tree: invalid token count");
    require(parents[0] == -1 && depths[0] == 0, "step_tree: invalid root");
    for (int i = 1; i < int(tokens.size()); ++i)
        require(parents[size_t(i)] >= 0 && parents[size_t(i)] < i && depths[size_t(i)] == depths[size_t(parents[size_t(i)])] + 1,
                "step_tree: invalid tree parent/depth");
    return step_impl(*this, tokens, nullptr, parents, depths);
}

namespace {
std::unique_ptr<Device<float>> step_impl(DecodeModel & self, const std::vector<int> & tokens, const std::vector<int> * next,
                                         const std::vector<int> & parents, const std::vector<int> & depths,
                                         DecodeModel::HostPrep * prepared, bool greedy_head, int run_passes) {
    const auto & cp = self.cp; const auto & c = self.c;
    const int h = self.h, width = self.width;
    const bool looped = self.loop_on();
    const int target_passes = run_passes > 0 ? run_passes : self.loop_passes();
    const bool do_loop = looped && target_passes >= 2;
    const int check_slots = do_loop ? self.state_slots() : c.layers;
    const auto * lad = looped ? cp.loop_adapter.get() : nullptr;
    const int cs = do_loop ? lad->cfg.core_start : 0;
    const int ce = do_loop ? lad->cfg.core_end : c.layers;
    const bool need_think_mask = do_loop && lad->cfg.loop_cd_omega != 0.0f && lad->cfg.loop_cd_thinking;
    auto & position = self.position; auto & history = self.history;
    auto & spec = self.spec; auto & spec_pos0 = self.spec_pos0; auto & spec_n = self.spec_n; auto & spec_hist0 = self.spec_hist0;
    auto & kv_capacity = self.kv_capacity; auto & experts = self.experts;
    auto & rec = self.rec; auto & att = self.att; auto & ple_past = self.ple_past;
    auto & ple_saved = self.ple_saved; auto & ple_old = self.ple_old;
    auto & pingpong = self.pingpong; auto & res_keep = self.res_keep; auto & res_keep_b = self.res_keep_b;
    auto & full_graphs = self.full_graphs; auto & keep_embeddings = self.keep_embeddings;
    auto & prep_next_ = self.prep_next_; auto & prompt_emb = self.prompt_emb;
    auto & cap_layers = self.cap_layers; auto & cap_out = self.cap_out; auto & cap_next_attn_mix = self.cap_next_attn_mix;
    self.join_accept();
    self.last_step_head_done = false;
    const int n = int(tokens.size());
    if (spec && n > DecodeModel::FullStepGraphs::kMaxN) {
        full_graphs.clear();
        self.clear_accept_graphs();
    }
    const bool tree_mode = !parents.empty() && n > 1;
    if (g_arena) g_arena->used = 0;
    const auto t_step0 = std::chrono::steady_clock::now();
    ResDump & dump = resdump(); const bool dumping = dump.on() && !spec;
    const bool split_non_first = cp.run.split && cp.run.split->rank() > 0 && !cp.run.owns_ple(c) &&
                                 !do_loop && !keep_embeddings && !dumping && self.img_rows.empty();
    const bool use_gpu_embd = !prepared && cp.gpu_embd_q5k() && self.img_rows.empty() && !prep_next_.valid() &&
                              !tree_mode && n >= 1 && g_arena && !g_persistent &&
                              !cp.rt.hot_map && !cp.run.split && !keep_embeddings && !dumping &&
                              position + n <= kv_capacity;
    const bool use_gpu_ple = use_gpu_embd && self.gpu_ple_active();
    int ple_tail_len = 0;
    int ple_tail[tqllm_cuda::kPleMetaInts - 1] = {};
    auto discard_prep_next = [&] {
        if (prep_next_.valid()) {
            const DecodeModel::HostPrep stale = prep_next_.get();
            history.rollback(stale.hist0);
        }
    };
    DecodeModel::HostPrep prep;
    if (prepared) {
        prep = std::move(*prepared);
    } else if (split_non_first && !tree_mode) {
        discard_prep_next();
        prep.tokens = tokens;
        prep.hist0 = history.size();
        (void) history.append_batch(tokens);
    } else if (use_gpu_embd) {
        prep.tokens = tokens;
        prep.hist0 = history.size();
        if (use_gpu_ple) {
            const auto & htoks = history.tokens();
            ple_tail_len = int(std::min<size_t>(htoks.size(), size_t(std::max(0, c.ple.ngram - 1))));
            for (int i = 0; i < ple_tail_len; ++i) ple_tail[i] = htoks[htoks.size() - 1 - size_t(i)];
            (void) history.append_batch(tokens);
            self.ple_clear();
        } else {
            const size_t ready = tree_mode ? 0 : self.ple_take(tokens, prep.hist0, prep.ple);
            const auto ids = tree_mode ? history.append_tree(tokens, parents) : history.append_batch(tokens);
            if (cp.run.owns_ple(c)) {
                const size_t per = ids.size() / tokens.size();  // rows per token
                std::vector<uint64_t> ple_rows(ids.begin() + long(ready * per), ids.end());
                if (!ple_rows.empty()) {
                    const auto rest = cp.file("per_layer_token_embd.weight").gather_rows("per_layer_token_embd.weight", ple_rows);
                    prep.ple.insert(prep.ple.end(), rest.begin(), rest.end());
                }
            }
        }
    } else if (tree_mode) {
        discard_prep_next();
        prep = self.prepare_host(tokens, &parents);
    } else {
        prep = self.take_prep(tokens);
    }
    if (next && !next->empty() && !split_non_first && !(cp.gpu_embd_q5k() && self.gpu_ple_active() && self.img_rows.empty() && !keep_embeddings))
        self.prepare_next(*next);
    spec_pos0 = position; spec_n = n; spec_hist0 = prep.hist0;
    const int sparse_from = std::max(2048, cp.run.qsa_from);
    const bool split_full_graph = tqllm::flashnext::split_full_step_graph_ok(
        spec, bool(cp.run.split), cp.run.head_only, cp.run.split ? cp.run.split->world() : 1,
        cp.rt.rows_to_all, looped, cap_layers && cap_out);
    const int fg_lo = split_full_graph ? int(cp.run.lr.lo) : 0;
    const int fg_hi = split_full_graph ? int(cp.run.lr.hi) : check_slots;
    const bool fg_has_embd = !split_full_graph || cp.run.split->rank() == 0;
    const bool fg_has_head = !split_full_graph || cp.run.last_rank;
    // Static full-step CUDA graph: 1 graph across this rank's trunk layers (+ output HC norm/mix + greedy head on the head rank).
    const int emb_tag = (prep.embedding.empty() ? 1 : 0) | (use_gpu_ple ? 2 : 0);
    const int loop_tag = do_loop ? target_passes : 1;
    const int warm_tag = (n > 1 ? 2 : 1) | ((position + n > sparse_from ? 1 : 0) << 2) | (emb_tag << 3) | ((tree_mode ? 1 : 0) << 5) | ((greedy_head ? 1 : 0) << 6) | ((loop_tag & 7) << 7) | ((spec ? 1 : 0) << 10);
    if (!tqllm::flashnext::eager_graph_debug() && !full_graphs.disabled() && n >= 1 && n <= DecodeModel::FullStepGraphs::kMaxN && g_arena && !g_persistent && !cp.rt.hot_map &&
        (!cp.run.split || split_full_graph) && !keep_embeddings && !dumping &&
        position > 0 && position + n <= kv_capacity) {
        if (fg_has_head && (!res_keep || res_keep->count < size_t(DecodeModel::FullStepGraphs::kMaxN) * width)) {
            PersistentAlloc keep;
            res_keep = std::make_unique<Device<float>>(size_t(DecodeModel::FullStepGraphs::kMaxN) * width);
        }
        if (full_graphs.kv_epoch != cp.rt.kv_epoch) {
            ++full_graphs.kv_epoch_gen;
            full_graphs.kv_epoch = cp.rt.kv_epoch;
        }
        const DecodeModel::FullStepGraphs::Epoch cur_epoch{
            cp.rt.bank_epoch, full_graphs.kv_epoch_gen, g_arena->base,
            (fg_has_head && res_keep) ? res_keep->p : nullptr, cap_out, cap_next_attn_mix};
        const bool warmed_stale = full_graphs.has_warmed_epoch && !(full_graphs.warmed_epoch == cur_epoch);
        if (full_graphs.runner.plan().would_invalidate(cur_epoch) || warmed_stale) {
            if (tqllm::debug_on("graphs") && full_graphs.exec_count() > 0) {
                const auto & prev = full_graphs.runner.plan().has_epoch() ? full_graphs.runner.plan().epoch() : full_graphs.warmed_epoch;
                std::fprintf(stderr, "tqllm: full-step graphs re-captured in a step (banks %s, kv %s, arena %s, res_keep %s, capture %s)\n",
                             prev.bank_epoch != cur_epoch.bank_epoch ? "new" : "same",
                             prev.kv_epoch_gen != cur_epoch.kv_epoch_gen ? "new" : "same",
                             prev.arena_base != cur_epoch.arena_base ? "new" : "same",
                             prev.res_keep_ptr != cur_epoch.res_keep_ptr ? "new" : "same",
                             (prev.cap_ptr != cur_epoch.cap_ptr || prev.cap_next_attn != cur_epoch.cap_next_attn) ? "new" : "same");
            }
            full_graphs.clear();
        }
        full_graphs.epoch = cp.rt.bank_epoch;
        full_graphs.arena_base = g_arena->base;
        full_graphs.warmed_epoch = cur_epoch;
        full_graphs.has_warmed_epoch = true;
        const bool warmed = std::find(full_graphs.warmed_tags.begin(), full_graphs.warmed_tags.end(), warm_tag) !=
                            full_graphs.warmed_tags.end();
        if (!warmed) full_graphs.warmed_tags.push_back(warm_tag);
        if (warmed) {
        static std::map<std::tuple<const void *, int, bool, uint64_t>, std::tuple<bool, int, bool>> static_ok;
        static std::map<const void *, std::vector<int>> qsa_layers_of;
        auto qit = qsa_layers_of.find(&cp);
        if (qit == qsa_layers_of.end()) {
            std::vector<int> ql;
            const int q_lo = cp.run.split ? int(cp.run.lr.lo) : 0;
            const int q_hi = cp.run.split ? int(cp.run.lr.hi) : self.state_slots();
            for (int sl = q_lo; sl < q_hi; ++sl) {
                const int phys = self.phys_layer(sl);
                if (c.compress_ratios[size_t(phys)] && cp.has_tensor("blk." + std::to_string(phys) + ".indexer.k_proj.weight")) ql.push_back(sl);
            }
            qit = qsa_layers_of.emplace(&cp, std::move(ql)).first;
        }
        const auto & qsa_layers = qit->second;
        const auto skey = std::make_tuple(&cp, n, spec, cp.rt.bank_epoch);
        auto sit = static_ok.find(skey);
        if (sit == static_ok.end()) {
            std::vector<int> slot_tmp;
            bool banks_ok = true;
            int r0 = -1;
            const int l_hi = split_full_graph ? fg_hi : c.layers;
            for (int l = fg_lo; l < l_hi && banks_ok; ++l) {
                if (!experts.full_bank(l, slot_tmp) || !tqllm::flashnext::device_maps(n, c.topk, experts.slots(l), c.experts, spec)) { banks_ok = false; break; }
                const Mat mg = experts.bank_mat(l, 0), mu = experts.bank_mat(l, 1), md = experts.bank_mat(l, 2);
                if (!mg.fmt->has_expert_matvec() || !mu.fmt->has_expert_matvec() || !md.fmt->has_expert_matvec()) { banks_ok = false; break; }
                if (!c.compress_ratios[l] && r0 < 0) r0 = l;
            }
            const bool tc_ok = qsa_layers.empty() || tqllm_cuda::qsa_tc_ok(cp.attention_heads, cp.attention_kvheads, cp.attention_dim);
            sit = static_ok.emplace(skey, std::make_tuple(banks_ok, r0, tc_ok)).first;
        }
        bool ok = std::get<0>(sit->second);
        int rec0 = std::get<1>(sit->second);
        const bool qsa_tc_supported = std::get<2>(sit->second);
        if (ok && position + n > sparse_from && (!qsa_tc_supported || kv_capacity / 4 < 1024)) ok = false;
        const int pos_bucket = tqllm::flashnext::decode_pos_bucket(position + n, kv_capacity, position + n > sparse_from);
        for (int sl = fg_lo; sl < fg_hi && ok; ++sl) {
            const int phys = self.phys_layer(sl);
            if (!c.compress_ratios[size_t(phys)]) {
                if (!rec[size_t(sl)].state || !rec[size_t(sl)].state2 || !rec[size_t(sl)].history || !rec[size_t(sl)].history2) ok = false;
            } else {
                // the rows this step writes on the device (a replay writes only them): an unwritten page is mapped when
                // a step first writes it (kv_step_rows; #241 round 3), not the bucket's rows up front
                const int acap = kv_cap(att[size_t(sl)], kv_capacity);
                const int tail_end = tqllm::flashnext::kv_step_rows_end(position, n, acap);
                const size_t k_rb = att[size_t(sl)].k ? att[size_t(sl)].k->bytes / size_t(acap) : 0;
                const size_t v_rb = att[size_t(sl)].v ? att[size_t(sl)].v->bytes / size_t(acap) : 0;
                if (att[size_t(sl)].k && att[size_t(sl)].v && att[size_t(sl)].len == position)
                    kv_decode_tail_to_device(att[size_t(sl)], k_rb, v_rb, position, tail_end);
                if (!att[size_t(sl)].k || !att[size_t(sl)].v || !att[size_t(sl)].k->range_on_device(k_rb, position, tail_end) ||
                    !att[size_t(sl)].v->range_on_device(v_rb, position, tail_end) || att[size_t(sl)].len != position) ok = false;
            }
        }
        for (int ql : qsa_layers) if (ql >= fg_lo && ql < fg_hi && ok && !att[size_t(ql)].qsa) ok = false;
        if (ok && cp.run.owns_ple(c)) for (int pl : c.ple_layers) if (!ple_past[size_t(pl)]) ok = false;
        if (ok) {
            for (int ql : qsa_layers)
                if (ql >= fg_lo && ql < fg_hi && att[size_t(ql)].qsa->size() > position) att[size_t(ql)].qsa->truncate(position);
            for (int ql : qsa_layers)
                if (ql >= fg_lo && ql < fg_hi && att[size_t(ql)].k && att[size_t(ql)].v && (att[size_t(ql)].k->any_host() || att[size_t(ql)].v->any_host())) make_host_gather(cp, ql);
            // Keep sparse vs dense topology split cleanly at sparse_from
            const int mode_tag = (position + n > sparse_from ? 1 : 0) | ((tree_mode ? 1 : 0) << 1) | (((fg_has_head && greedy_head) ? 1 : 0) << 2) | ((spec ? 1 : 0) << 3);
            // every recurrent layer's current state / history buffer (their swaps need not be in step across a prefill: a graph
            // kept from an earlier request must match each layer's parity, not only the first layer's)
            uintptr_t rec_sig = 0;
            for (int sl = fg_lo; sl < fg_hi; ++sl) {
                const int phys = self.phys_layer(sl);
                if (!c.compress_ratios[size_t(phys)])
                    rec_sig = rec_sig * 1000003u ^ (uintptr_t(rec[size_t(sl)].state->p) + 0x9e3779b97f4a7c15ULL * uintptr_t(rec[size_t(sl)].history->p));
            }
            const DecodeModel::FullStepGraphs::Key gkey{
                n, (pos_bucket << 10) | ((loop_tag & 15) << 6) | (emb_tag << 4) | (mode_tag & 15),
                rec0 >= 0 ? uintptr_t(rec[rec0].state->p) : uintptr_t(0), rec_sig};
            auto stage_step_inputs = [&] {
                *full_graphs.h_pos_ptr() = position;
                int * hm = full_graphs.h_ple_meta_ptr();
                hm[0] = ple_tail_len;
                for (int i = 0; i < tqllm_cuda::kPleMetaInts - 1; ++i) hm[1 + i] = i < ple_tail_len ? ple_tail[i] : 0;
                if (fg_has_embd) {
                    if (prep.embedding.empty()) std::copy(tokens.begin(), tokens.end(), full_graphs.h_toks_ptr());
                    else ck(cudaMemcpyAsync(full_graphs.de->p, prep.embedding.data(), size_t(n) * h * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
                }
                ck(cudaMemcpyAsync(full_graphs.d_step_in->p, full_graphs.h_step_in,
                                   size_t(1 + tqllm_cuda::kPleMetaInts + (fg_has_embd ? n : 0)) * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
                if (!use_gpu_ple && !prep.ple.empty())
                    ck(cudaMemcpyAsync(full_graphs.dp->p, prep.ple.data(), prep.ple.size() * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
                if (tree_mode) {
                    std::copy(parents.begin(), parents.end(), full_graphs.h_par);
                    std::copy(depths.begin(), depths.end(), full_graphs.h_dep);
                    ck(cudaMemcpyAsync(full_graphs.d_par->p, full_graphs.h_par, size_t(n) * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
                    ck(cudaMemcpyAsync(full_graphs.d_dep->p, full_graphs.h_dep, size_t(n) * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
                }
                if (need_think_mask && full_graphs.h_think_mask && full_graphs.d_think_mask) {
                    if (tree_mode) self.think_tracker.eval_tree(tokens.data(), parents.data(), n, full_graphs.h_think_mask, true);
                    else self.think_tracker.eval(tokens.data(), n, full_graphs.h_think_mask, false, true);
                    ck(cudaMemcpyAsync(full_graphs.d_think_mask->p, full_graphs.h_think_mask, size_t(n) * sizeof(uint8_t), cudaMemcpyHostToDevice, cudaStreamPerThread));
                }
            };
            const size_t hop_bytes = size_t(n) * size_t(width) * sizeof(float);
            auto launch_step = [&](auto && go) {
                if (split_full_graph && !fg_has_embd) {
                    DecodeModel::split_join();
                    cp.run.split->recv(full_graphs.res0->p, hop_bytes, 0, cudaStreamPerThread);
                }
                stage_step_inputs();
                go();
                if (split_full_graph && !fg_has_head) {
                    const float * send_ptr = (fg_hi > fg_lo) ? full_graphs.pp[(fg_hi - fg_lo - 1) & 1]->p : full_graphs.res0->p;
                    DecodeModel::split_join();
                    cp.run.split->send(send_ptr, hop_bytes, 1, cudaStreamPerThread);
                }
            };
            auto advance_host_replay = [&] {
                for (int sl = fg_lo; sl < fg_hi; ++sl) {
                    const int phys = self.phys_layer(sl);
                    if (!c.compress_ratios[size_t(phys)]) {
                        std::swap(rec[size_t(sl)].history, rec[size_t(sl)].history2);
                        std::swap(rec[size_t(sl)].state, rec[size_t(sl)].state2);
                        rec[size_t(sl)].last_n = n;
                    } else {
                        att[size_t(sl)].len += n;
                        if (!tree_mode && att[size_t(sl)].qsa) att[size_t(sl)].qsa->advance_dpos(n);
                    }
                }
            };
            auto finish_graph_step = [&] {
                self.last_step_head_done = fg_has_head && greedy_head;
                if (do_loop && !tree_mode) {
                    uint8_t dummy[DecodeModel::FullStepGraphs::kMaxN];
                    self.think_tracker.eval(tokens.data(), n, full_graphs.h_think_mask ? full_graphs.h_think_mask : dummy, true, true);
                }
                position += n;
                return std::make_unique<Device<float>>(Device<float>::View{}, full_graphs.out->p, size_t(n) * h);
            };
            if (full_graphs.runner.try_replay(cudaStreamPerThread, gkey, cur_epoch, [&](auto && go) { launch_step(go); })) {
                advance_host_replay();
                return finish_graph_step();
            }
            full_graphs.runner.set_max_slots(cudaStreamPerThread, tqllm::flashnext::resolve_graph_cache_cap(false));
            std::vector<int> saved_len(size_t(check_slots), 0), saved_qsa(size_t(check_slots), 0), saved_lastn(size_t(check_slots), 0);
            std::vector<const void *> saved_hist(size_t(check_slots), nullptr), saved_state(size_t(check_slots), nullptr);
            for (int sl = fg_lo; sl < fg_hi; ++sl) {
                saved_len[size_t(sl)] = att[size_t(sl)].len;
                saved_qsa[size_t(sl)] = att[size_t(sl)].qsa ? att[size_t(sl)].qsa->size() : 0;
                saved_lastn[size_t(sl)] = rec[size_t(sl)].last_n;
                saved_hist[size_t(sl)] = rec[size_t(sl)].history.get();
                saved_state[size_t(sl)] = rec[size_t(sl)].state.get();
            }
            const size_t arena_used = g_arena->used;
            auto restore_host_state = [&] {
                for (int sl = fg_lo; sl < fg_hi; ++sl) {
                    const int phys = self.phys_layer(sl);
                    if (!c.compress_ratios[size_t(phys)]) {
                        if (rec[size_t(sl)].history.get() != saved_hist[size_t(sl)])
                            std::swap(rec[size_t(sl)].history, rec[size_t(sl)].history2);
                        if (rec[size_t(sl)].state.get() != saved_state[size_t(sl)])
                            std::swap(rec[size_t(sl)].state, rec[size_t(sl)].state2);
                        rec[size_t(sl)].last_n = saved_lastn[size_t(sl)];
                    }
                    att[size_t(sl)].len = saved_len[size_t(sl)];
                    if (att[size_t(sl)].qsa && att[size_t(sl)].qsa->size() != saved_qsa[size_t(sl)])
                        att[size_t(sl)].qsa->truncate(saved_qsa[size_t(sl)]);
                }
                if (g_arena) g_arena->used = arena_used;
            };
            auto prepare_capture = [&] {
                PersistentAlloc keep;
                if (!full_graphs.de) full_graphs.de = std::make_unique<Device<float>>(size_t(DecodeModel::FullStepGraphs::kMaxN) * h);
                if (!full_graphs.dp) full_graphs.dp = std::make_unique<Device<float>>(size_t(DecodeModel::FullStepGraphs::kMaxN) * h);
                if (!full_graphs.out) full_graphs.out = std::make_unique<Device<float>>(size_t(DecodeModel::FullStepGraphs::kMaxN) * h);
                if (!full_graphs.res0) full_graphs.res0 = std::make_unique<Device<float>>(size_t(DecodeModel::FullStepGraphs::kMaxN) * width);
                full_graphs.ensure_step_in();
                if (fg_has_head && (spec || greedy_head)) {
                    if (!full_graphs.head_in) full_graphs.head_in = std::make_unique<Device<__half>>(size_t(DecodeModel::FullStepGraphs::kMaxN) * h);
                    if (!full_graphs.d_verify_ids) full_graphs.d_verify_ids = std::make_unique<Device<uint32_t>>(DecodeModel::FullStepGraphs::kMaxN);
                    if (!full_graphs.h_verify_ids) ck(cudaHostAlloc(&full_graphs.h_verify_ids, size_t(DecodeModel::FullStepGraphs::kMaxN) * sizeof(uint32_t), cudaHostAllocDefault));
                    if (cp.head_argmax_uses_topk16()) {
                        const size_t scr_f = (tqllm_cuda::u4h_topk16_scratch_bytes(DecodeModel::FullStepGraphs::kMaxN) + 3) / 4;
                        if (!full_graphs.head_scr || full_graphs.head_scr->count < scr_f) full_graphs.head_scr = std::make_unique<Device<float>>(scr_f);
                    } else {
                        if (!full_graphs.head_out) full_graphs.head_out = std::make_unique<Device<float>>(size_t(DecodeModel::FullStepGraphs::kMaxN) * size_t(cp.vocab_rows()));
                        if (!full_graphs.head_arg_scr) full_graphs.head_arg_scr = std::make_unique<Device<uint32_t>>(size_t(DecodeModel::FullStepGraphs::kMaxN) * 128 * 2);
                    }
                }
                if (tree_mode) {
                    if (!full_graphs.d_par) full_graphs.d_par = std::make_unique<Device<int>>(DecodeModel::FullStepGraphs::kMaxN);
                    if (!full_graphs.d_dep) full_graphs.d_dep = std::make_unique<Device<int>>(DecodeModel::FullStepGraphs::kMaxN);
                    if (!full_graphs.h_par) ck(cudaHostAlloc(&full_graphs.h_par, size_t(DecodeModel::FullStepGraphs::kMaxN) * sizeof(int), cudaHostAllocDefault));
                    if (!full_graphs.h_dep) ck(cudaHostAlloc(&full_graphs.h_dep, size_t(DecodeModel::FullStepGraphs::kMaxN) * sizeof(int), cudaHostAllocDefault));
                }
                for (int p = 0; p < 2; ++p)
                    if (!full_graphs.pp[p] || full_graphs.pp[p]->count < size_t(DecodeModel::FullStepGraphs::kMaxN) * width)
                        full_graphs.pp[p] = std::make_unique<Device<float>>(size_t(DecodeModel::FullStepGraphs::kMaxN) * width);
                if (do_loop) {
                    (void) cp.blas();
                    self.loop_scratch.ensure(DecodeModel::FullStepGraphs::kMaxN, width, c.hc, lad->max_rank());
                    if (!full_graphs.d_think_mask) full_graphs.d_think_mask = std::make_unique<Device<uint8_t>>(DecodeModel::FullStepGraphs::kMaxN);
                    if (!full_graphs.h_think_mask) ck(cudaHostAlloc(&full_graphs.h_think_mask, size_t(DecodeModel::FullStepGraphs::kMaxN), cudaHostAllocDefault));
                }
                for (int sl = fg_lo; sl < fg_hi; ++sl) {
                    const int phys = self.phys_layer(sl);
                    if (c.compress_ratios[size_t(phys)] && att[size_t(sl)].qsa) {
                        att[size_t(sl)].qsa->reserve_dpos(DecodeModel::FullStepGraphs::kMaxN, cudaStreamPerThread);
                        att[size_t(sl)].qsa->prepare_rope(tqllm::flashnext::graph_prepare_rope_last(position, n, kv_capacity), cudaStreamPerThread);
                        if (tree_mode && (!att[size_t(sl)].ik_saved || att[size_t(sl)].ik_saved->count < size_t(DecodeModel::FullStepGraphs::kMaxN) * 128))
                            att[size_t(sl)].ik_saved = std::make_unique<Device<float>>(size_t(DecodeModel::FullStepGraphs::kMaxN) * 128);
                    }
                    if (!c.compress_ratios[size_t(phys)] && spec && n > 1) {
                        auto & r = rec[size_t(sl)];
                        const int kh = cp.key_heads, vh = cp.value_heads, sd = cp.state_dim, ch = (2 * kh + vh) * sd;
                        auto grow = [](std::unique_ptr<Device<float>> & d, size_t cnt) { if (!d || d->count < cnt) d = std::make_unique<Device<float>>(cnt); };
                        grow(r.old_history, r.history->count);
                        grow(r.qkv_saved, size_t(DecodeModel::FullStepGraphs::kMaxN) * ch);
                        grow(r.conv_saved, size_t(DecodeModel::FullStepGraphs::kMaxN) * ch);
                        grow(r.a_saved, size_t(DecodeModel::FullStepGraphs::kMaxN) * vh);
                        grow(r.b_saved, size_t(DecodeModel::FullStepGraphs::kMaxN) * vh);
                        grow(r.replay_out, size_t(DecodeModel::FullStepGraphs::kMaxN) * vh * sd);
                        if (tree_mode) {
                            grow(r.qk_ws, size_t(DecodeModel::FullStepGraphs::kMaxN) * 2 * kh * sd);
                            grow(r.gates_ws, size_t(DecodeModel::FullStepGraphs::kMaxN) * 2 * vh);
                        }
                    }
                }
                if (position + n > sparse_from) {
                    const int qb = DecodeModel::FullStepGraphs::kMaxN;
                    if (!full_graphs.qsa_batch || full_graphs.qsa_batch->max_queries < qb || full_graphs.qsa_batch->max_blocks < (kv_capacity + 3) / 4 || !full_graphs.qsa_batch->lean) {
                        full_graphs.qsa_batch.reset();
                        full_graphs.qsa_batch = std::make_unique<tqllm_cuda::QsaBatchScratch>(qb, kv_capacity, 4, 2048);
                    }
                    if (!full_graphs.qsa_batch->lean)
                        throw tqllm::GraphCaptureError(cudaErrorInvalidValue, "QSA batch scratch not lean");
                }
                for (int sl = fg_lo; sl < fg_hi; ++sl) {
                    const int phys = self.phys_layer(sl);
                    if (std::find(c.ple_layers.begin(), c.ple_layers.end(), phys) != c.ple_layers.end() && spec && ple_past[size_t(sl)]) {
                        if (!ple_old[size_t(sl)]) ple_old[size_t(sl)] = std::make_unique<Device<float>>(ple_past[size_t(sl)]->count);
                        if (!ple_saved[size_t(sl)] || ple_saved[size_t(sl)]->count < size_t(DecodeModel::FullStepGraphs::kMaxN) * width)
                            ple_saved[size_t(sl)] = std::make_unique<Device<float>>(size_t(DecodeModel::FullStepGraphs::kMaxN) * width);
                    }
                }
            };
            auto capture_body = [&](uint32_t) {
                SideBranchAbortGuard sb_guard;
                struct RestoreGuard {
                    decltype(restore_host_state) & fn;
                    ~RestoreGuard() { fn(); }
                } restore_guard{restore_host_state};
                const size_t mallocs0_cap = g_capture_mallocs;
                {
                    auto residual = std::make_unique<Device<float>>(Device<float>::View{}, full_graphs.res0->p, size_t(width) * n);
                    if (fg_has_embd) {
                        if (prep.embedding.empty())
                            tqllm_cuda::fn_gather_q5k_rows_f32(cp.gpu_embd_q5k(), full_graphs.d_toks_ptr(), full_graphs.de->p, h, n, cp.gpu_embd_vocab(), nullptr);
                        tqllm_cuda::hc_init(full_graphs.de->p, residual->p, h, c.hc, n, nullptr);
                    }
                    if (use_gpu_ple)
                        tqllm_cuda::fn_gather_ple_iq4nl(cp.gpu_ple_iq4nl(), full_graphs.d_ple_meta_ptr(), full_graphs.d_toks_ptr(),
                                                        full_graphs.dp->p, cp.gpu_ple_hash(), n, nullptr);
                    const float * ple_ptr = (use_gpu_ple || !prep.ple.empty()) ? full_graphs.dp->p : nullptr;
                    const size_t base = g_arena->used;
                    if (!do_loop) {
                        for (int layer = fg_lo; layer < fg_hi; ++layer) {
                            auto & pp = full_graphs.pp[(layer - fg_lo) & 1];
                            self.layer_forward_step(layer, residual, n, ple_ptr, nullptr, experts, nullptr, nullptr, true,
                                                    full_graphs.dpos_ptr(), pos_bucket, pp->p, full_graphs.qsa_batch.get(),
                                                    tree_mode ? full_graphs.d_par->p : nullptr, tree_mode ? full_graphs.d_dep->p : nullptr,
                                                    layer, 0);
                            self.capture(layer, residual->p, n);
                            g_arena->used = base;
                        }
                    } else {
                        int pp_idx = 0;
                        auto run_cap_layer = [&](int layer, int sl, int lp, bool cap_it) {
                            auto & pp = full_graphs.pp[pp_idx & 1]; ++pp_idx;
                            self.layer_forward_step(layer, residual, n, ple_ptr, nullptr, experts, nullptr, nullptr, true,
                                                    full_graphs.dpos_ptr(), pos_bucket, pp->p, full_graphs.qsa_batch.get(),
                                                    tree_mode ? full_graphs.d_par->p : nullptr, tree_mode ? full_graphs.d_dep->p : nullptr,
                                                    sl, lp);
                            if (cap_it) self.capture(layer, residual->p, n);
                            g_arena->used = base;
                        };
                        for (int layer = 0; layer < cs; ++layer) run_cap_layer(layer, layer, 0, true);
                        ck(cudaMemcpyAsync(self.loop_scratch.anchor->p, residual->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
                        for (int layer = cs; layer < ce; ++layer) run_cap_layer(layer, layer, 0, false);
                        ck(cudaMemcpyAsync(self.loop_scratch.mfirst->p, residual->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
                        ck(cudaMemcpyAsync(self.loop_scratch.mprev->p, residual->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
                        for (int p = 1; p < target_passes; ++p) {
                            auto & pp_we = full_graphs.pp[pp_idx & 1]; ++pp_idx;
                            lad->run_workspace_entry(cp.blas(), self.loop_scratch.anchor->p, residual->p, pp_we->p, n, p, self.loop_scratch, nullptr);
                            residual = std::make_unique<Device<float>>(Device<float>::View{}, pp_we->p, size_t(n) * width);
                            const bool is_last = (p == target_passes - 1);
                            for (int layer = cs; layer < ce; ++layer) {
                                const int ci = layer - cs;
                                if (ci < int(lad->mixers.size()) && lad->mixers[size_t(ci)].present && !lad->mixers[size_t(ci)].identity) {
                                    auto & pp_mx = full_graphs.pp[pp_idx & 1]; ++pp_idx;
                                    lad->run_cross_pass_mixer(cp.blas(), ci, residual->p, self.loop_scratch.mprev->p, pp_mx->p, n, p, self.loop_scratch, nullptr);
                                    residual = std::make_unique<Device<float>>(Device<float>::View{}, pp_mx->p, size_t(n) * width);
                                }
                                run_cap_layer(layer, self.state_slot(layer, p), p, is_last);
                            }
                            if (!is_last) ck(cudaMemcpyAsync(self.loop_scratch.mprev->p, residual->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
                        }
                        if (need_think_mask) {
                            const float * mref = (lad->cfg.loop_cd_ref == "prev") ? self.loop_scratch.mprev->p : self.loop_scratch.mfirst->p;
                            auto & pp_cd = full_graphs.pp[pp_idx & 1]; ++pp_idx;
                            lad->run_loop_cd(residual->p, mref, full_graphs.d_think_mask->p, pp_cd->p, n, target_passes, nullptr);
                            residual = std::make_unique<Device<float>>(Device<float>::View{}, pp_cd->p, size_t(n) * width);
                        }
                        for (int layer = ce; layer < c.layers; ++layer) run_cap_layer(layer, layer, 1, true);
                    }
                    if (fg_has_head) {
                        Device<float> norm(size_t(width) * n);
                        tqllm_cuda::hc_norm(residual->p, cp.dense_device("output_hc_norm.weight"), norm.p, h, c.hc, n, float(cp.epsilon), nullptr);
                        mix_device(cp, "output_hc_", norm.p, n, full_graphs.out->p, nullptr);
                        if (spec) ck(cudaMemcpyAsync(res_keep->p, residual->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
                        if (greedy_head) {
                            cp.head_argmax_into(full_graphs.out->p, n, full_graphs.head_in->p,
                                                full_graphs.head_out ? full_graphs.head_out->p : nullptr,
                                                full_graphs.head_scr ? full_graphs.head_scr->p : nullptr,
                                                full_graphs.d_verify_ids->p,
                                                full_graphs.head_arg_scr ? full_graphs.head_arg_scr->p : nullptr);
                            ck(cudaMemcpyAsync(full_graphs.h_verify_ids, full_graphs.d_verify_ids->p, size_t(n) * sizeof(uint32_t), cudaMemcpyDeviceToHost, nullptr));
                        }
                    }
                }
                if (tqllm::flashnext::graph_test_hooks().fail_full_step_oom > 0) {
                    --tqllm::flashnext::graph_test_hooks().fail_full_step_oom;
                    throw tqllm::GraphCaptureError(cudaErrorMemoryAllocation, "full-step graph capture: out of memory");
                }
                if (!tqllm::flashnext::capture_cacheable(mallocs0_cap, g_capture_mallocs)) {
                    throw tqllm::GraphCaptureError(cudaErrorInvalidValue, "buffers outside the arena");
                }
                sb_guard.ok = true;
            };
            // capture_body restored rec/att/qsa on exit, so launch_captured submits first and advances host state
            // only after submission succeeds (preventing host/device drift if staging or split recv/launch throws).
            auto launch_captured = [&](auto && go, bool was_captured) {
                launch_step(go);
                advance_host_replay();
                if (was_captured) {
                    if (tqllm::debug_on("graphs"))
                        std::fprintf(stderr, "tqllm: captured static full-step graph n=%d bucket=%d tree=%d (kept, total %zu)\n",
                                     n, pos_bucket, tree_mode ? 1 : 0, full_graphs.exec_count());
                    full_graphs.state_sig = self.graph_state_sig();  // the buffers this graph holds (reset_for_request)
                }
            };
            if (full_graphs.runner.run_custom(cudaStreamPerThread, gkey, cur_epoch, 1u,
                                              prepare_capture, capture_body, launch_captured,
                                              [] { SideBranch::release_aborted_frees(); })) {
                return finish_graph_step();
            }
        }
        }
    }
    std::unique_ptr<Device<int>> d_toks;
    auto ensure_dtoks = [&] {
        if (!d_toks) { d_toks = std::make_unique<Device<int>>(size_t(n)); d_toks->put(tokens); }
        return d_toks->p;
    };
    const bool gpu_ple_run = use_gpu_ple && cp.run.owns_ple(c) && prep.ple.empty();
    Device<float> dp(gpu_ple_run ? size_t(n) * h : prep.ple.size());
    if (gpu_ple_run) {
        std::vector<int> h_meta(tqllm_cuda::kPleMetaInts, 0);
        h_meta[0] = ple_tail_len;
        for (int i = 0; i < tqllm_cuda::kPleMetaInts - 1; ++i) h_meta[1 + i] = i < ple_tail_len ? ple_tail[i] : 0;
        Device<int> d_meta(tqllm_cuda::kPleMetaInts);
        d_meta.put(h_meta);
        tqllm_cuda::fn_gather_ple_iq4nl(cp.gpu_ple_iq4nl(), d_meta.p, ensure_dtoks(), dp.p, cp.gpu_ple_hash(), n, nullptr);
    } else if (!prep.ple.empty()) {
        dp.put(prep.ple);
    }
    auto residual = std::make_unique<Device<float>>(size_t(width) * n);
    std::future<void> emb_copy;  // joined before prep goes out of scope
    if (!split_non_first) {
        const bool gpu_emb_run = prep.embedding.empty() && cp.gpu_embd_q5k() && self.img_rows.empty() && !keep_embeddings;
        if (gpu_emb_run) {
            Device<float> de(size_t(n) * h);
            tqllm_cuda::fn_gather_q5k_rows_f32(cp.gpu_embd_q5k(), ensure_dtoks(), de.p, h, n, cp.gpu_embd_vocab(), nullptr);
            tqllm_cuda::hc_init(de.p, residual->p, h, c.hc, n, nullptr);
        } else {
            if (prep.embedding.empty()) {
                std::vector<uint64_t> rows(tokens.begin(), tokens.end());
                prep.embedding = cp.file("token_embd.weight").gather_rows("token_embd.weight", rows);
            }
            Device<float> de(prep.embedding.size());
            de.put(prep.embedding);
            if (keep_embeddings) emb_copy = std::async(std::launch::async, [dst = prompt_emb.p.get() + size_t(position) * h, &prep] {
                std::memcpy(dst, prep.embedding.data(), prep.embedding.size() * sizeof(float)); });
            tqllm_cuda::hc_init(de.p, residual->p, h, c.hc, n, nullptr);
        }
    }
    d_toks.reset();
    if (dumping) { dump.begin(width, c.layers); dump.take(0, residual->p + size_t(n - 1) * width); }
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
        const bool use_wb = self.prefill_wide_bf16(std::min(sub, n));
        if (use_wb) {
            if (!res_keep_b || res_keep_b->count < size_t(n) * width) { PersistentAlloc keep; res_keep_b.reset(); res_keep_b = std::make_unique<Device<__nv_bfloat16>>(size_t(n) * width); }
            tqllm_cuda::wide_pack(res_keep->p, res_keep_b->p, int64_t(n) * width, nullptr);
        }
        if (!do_loop) {
            if (use_wb) {
                self.trunk_layers([&](int layer) { self.prefill_layer(layer, nullptr, n, dp.p, experts, nullptr, res_keep_b->p); self.capture(layer, res_keep_b->p, n); g_arena->used = base;
                                                   if (dumping) dump.take(layer + 1, res_keep_b->p + size_t(n - 1) * width); },
                                  [&] { return static_cast<void *>(res_keep_b->p); }, size_t(n) * width * sizeof(__nv_bfloat16), n);
                tqllm_cuda::wide_unpack(res_keep_b->p, res_keep->p, int64_t(n) * width, nullptr);
            } else {
                self.trunk_layers([&](int layer) { self.prefill_layer(layer, res_keep->p, n, dp.p, experts); self.capture(layer, res_keep->p, n); g_arena->used = base;
                                                   if (dumping) dump.take(layer + 1, res_keep->p + size_t(n - 1) * width); },
                                  [&] { return static_cast<void *>(res_keep->p); }, size_t(n) * width * sizeof(float), n);
            }
        } else {
            (void) cp.blas();
            constexpr int kLoopTile = 128;
            self.loop_scratch.ensure(std::min(n, kLoopTile), width, c.hc, lad->max_rank());
            std::unique_ptr<Device<float>> pf_anchor, pf_mprev, pf_mfirst, pf_tile_out;
            std::unique_ptr<Device<uint8_t>> pf_think;
            {
                PersistentAlloc keep;
                pf_anchor = std::make_unique<Device<float>>(size_t(n) * size_t(width));
                pf_mprev = std::make_unique<Device<float>>(size_t(n) * size_t(width));
                pf_tile_out = std::make_unique<Device<float>>(size_t(std::min(n, kLoopTile)) * size_t(width));
                if (need_think_mask) {
                    if (lad->cfg.loop_cd_ref != "prev") pf_mfirst = std::make_unique<Device<float>>(size_t(n) * size_t(width));
                    std::vector<uint8_t> h_mask(size_t(n), 1);
                    self.think_tracker.eval(tokens.data(), n, h_mask.data(), false, true);
                    pf_think = std::make_unique<Device<uint8_t>>(size_t(n));
                    pf_think->put(h_mask);
                }
            }
            auto run_pf = [&](int layer, int sl, int lp, int next_l, bool cap_it) {
                if (use_wb) {
                    self.prefill_layer(layer, nullptr, n, dp.p, experts, nullptr, res_keep_b->p, sl, lp, next_l);
                    if (cap_it) self.capture(layer, res_keep_b->p, n);
                    if (dumping && (lp == 0 || lp == target_passes - 1 || layer >= ce)) dump.take(layer + 1, res_keep_b->p + size_t(n - 1) * width);
                } else {
                    self.prefill_layer(layer, res_keep->p, n, dp.p, experts, nullptr, nullptr, sl, lp, next_l);
                    if (cap_it) self.capture(layer, res_keep->p, n);
                    if (dumping && (lp == 0 || lp == target_passes - 1 || layer >= ce)) dump.take(layer + 1, res_keep->p + size_t(n - 1) * width);
                }
                g_arena->used = base;
            };
            for (int l = 0; l < cs; ++l) run_pf(l, l, 0, l + 1, true);
            if (use_wb) tqllm_cuda::wide_unpack(res_keep_b->p, res_keep->p, int64_t(n) * width, nullptr);
            ck(cudaMemcpyAsync(pf_anchor->p, res_keep->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
            for (int l = cs; l < ce; ++l) run_pf(l, l, 0, l + 1 < ce ? l + 1 : cs, false);
            if (use_wb) tqllm_cuda::wide_unpack(res_keep_b->p, res_keep->p, int64_t(n) * width, nullptr);
            ck(cudaMemcpyAsync(pf_mprev->p, res_keep->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
            if (pf_mfirst) ck(cudaMemcpyAsync(pf_mfirst->p, res_keep->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
            for (int p = 1; p < target_passes; ++p) {
                for (int off = 0; off < n; off += kLoopTile) {
                    const int cnt = std::min(kLoopTile, n - off);
                    lad->run_workspace_entry(cp.blas(), pf_anchor->p + size_t(off) * width, pf_mprev->p + size_t(off) * width,
                                             res_keep->p + size_t(off) * width, cnt, p, self.loop_scratch, nullptr);
                }
                if (use_wb) tqllm_cuda::wide_pack(res_keep->p, res_keep_b->p, int64_t(n) * width, nullptr);
                const bool is_last = (p == target_passes - 1);
                for (int l = cs; l < ce; ++l) {
                    const int ci = l - cs;
                    if (ci < int(lad->mixers.size()) && lad->mixers[size_t(ci)].present && !lad->mixers[size_t(ci)].identity) {
                        if (use_wb) tqllm_cuda::wide_unpack(res_keep_b->p, res_keep->p, int64_t(n) * width, nullptr);
                        for (int off = 0; off < n; off += kLoopTile) {
                            const int cnt = std::min(kLoopTile, n - off);
                            lad->run_cross_pass_mixer(cp.blas(), ci, res_keep->p + size_t(off) * width,
                                                      pf_mprev->p + size_t(off) * width, pf_tile_out->p, cnt, p, self.loop_scratch, nullptr);
                            ck(cudaMemcpyAsync(res_keep->p + size_t(off) * width, pf_tile_out->p, size_t(cnt) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
                        }
                        if (use_wb) tqllm_cuda::wide_pack(res_keep->p, res_keep_b->p, int64_t(n) * width, nullptr);
                    }
                    const int next_l = (l + 1 < ce) ? (l + 1) : (!is_last ? cs : (ce < c.layers ? ce : -1));
                    run_pf(l, self.state_slot(l, p), p, next_l, is_last);
                }
                if (!is_last) {
                    if (use_wb) tqllm_cuda::wide_unpack(res_keep_b->p, res_keep->p, int64_t(n) * width, nullptr);
                    ck(cudaMemcpyAsync(pf_mprev->p, res_keep->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
                }
            }
            if (need_think_mask) {
                if (use_wb) tqllm_cuda::wide_unpack(res_keep_b->p, res_keep->p, int64_t(n) * width, nullptr);
                const float * mref_base = (lad->cfg.loop_cd_ref == "prev") ? pf_mprev->p : pf_mfirst->p;
                for (int off = 0; off < n; off += kLoopTile) {
                    const int cnt = std::min(kLoopTile, n - off);
                    lad->run_loop_cd(res_keep->p + size_t(off) * width, mref_base + size_t(off) * width,
                                     pf_think->p + off, pf_tile_out->p, cnt, target_passes, nullptr);
                    ck(cudaMemcpyAsync(res_keep->p + size_t(off) * width, pf_tile_out->p, size_t(cnt) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
                }
                if (use_wb) tqllm_cuda::wide_pack(res_keep->p, res_keep_b->p, int64_t(n) * width, nullptr);
            }
            pf_anchor.reset(); pf_mprev.reset(); pf_mfirst.reset(); pf_think.reset(); pf_tile_out.reset();
            for (int l = ce; l < c.layers; ++l) run_pf(l, l, 1, l + 1 < c.layers ? l + 1 : -1, true);
            if (use_wb) tqllm_cuda::wide_unpack(res_keep_b->p, res_keep->p, int64_t(n) * width, nullptr);
        }
        if (dumping) dump.write(n, position + n);
        if (do_loop && !tree_mode) {
            std::vector<uint8_t> dummy(size_t(n), 1);
            self.think_tracker.eval(tokens.data(), n, dummy.data(), true, true);
        }
        position += n;
        Device<float> norm(size_t(width) * n);
        tqllm_cuda::hc_norm(res_keep->p, cp.dense_device("output_hc_norm.weight"), norm.p, h, c.hc, n, float(cp.epsilon), nullptr);
        auto out = std::make_unique<Device<float>>(size_t(h) * n);
        mix_device(cp, "output_hc_", norm.p, n, out->p, nullptr);
        return out;
    }
    if (tree_mode) {
        PersistentAlloc keep;
        full_graphs.ensure_step_in();
        if (!full_graphs.d_par) full_graphs.d_par = std::make_unique<Device<int>>(DecodeModel::FullStepGraphs::kMaxN);
        if (!full_graphs.d_dep) full_graphs.d_dep = std::make_unique<Device<int>>(DecodeModel::FullStepGraphs::kMaxN);
        ck(cudaMemcpy(full_graphs.dpos_ptr(), &position, sizeof(int), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(full_graphs.d_par->p, parents.data(), size_t(n) * sizeof(int), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(full_graphs.d_dep->p, depths.data(), size_t(n) * sizeof(int), cudaMemcpyHostToDevice));
    }
    const int eager_dpos_max = tree_mode ? position : 0;
    const bool layer_reset = g_arena && (!spec || do_loop);
    const size_t base = g_arena ? g_arena->used : 0;
    if (!do_loop) {
        self.trunk_layers([&](int layer) {
            self.layer_forward(layer, residual, n, dp.p, nullptr, experts, nullptr, nullptr,
                               tree_mode ? full_graphs.dpos_ptr() : nullptr, eager_dpos_max,
                               tree_mode ? full_graphs.d_par->p : nullptr, tree_mode ? full_graphs.d_dep->p : nullptr);
            self.capture(layer, residual->p, n);
            if (dumping) dump.take(layer + 1, residual->p + size_t(n - 1) * width);
            if (!layer_reset) return;
            auto & pp = pingpong[layer & 1];
            if (!pp || pp->count < size_t(n) * width) { PersistentAlloc keep; pp = std::make_unique<Device<float>>(size_t(n) * width); }
            ck(cudaMemcpyAsync(pp->p, residual->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
            residual = std::make_unique<Device<float>>(Device<float>::View{}, pp->p, size_t(n) * width);
            g_arena->used = base;
        }, [&] { return static_cast<void *>(residual->p); }, size_t(n) * width * sizeof(float), n);
    } else {
        (void) cp.blas();
        self.loop_scratch.ensure(std::max(n, 16), width, c.hc, lad->max_rank());
        std::vector<uint8_t> h_mask;
        if (need_think_mask) {
            h_mask.resize(size_t(n), 1);
            if (tree_mode) self.think_tracker.eval_tree(tokens.data(), parents.data(), n, h_mask.data(), true);
            else self.think_tracker.eval(tokens.data(), n, h_mask.data(), false, true);
            ck(cudaMemcpyAsync(self.loop_scratch.think_mask->p, h_mask.data(), size_t(n) * sizeof(uint8_t), cudaMemcpyHostToDevice, nullptr));
        }
        int pp_idx = 0;
        auto finish_layer = [&](int layer, bool cap_it) {
            if (cap_it) self.capture(layer, residual->p, n);
            if (dumping) dump.take(layer + 1, residual->p + size_t(n - 1) * width);
            if (!layer_reset) return;
            auto & pp = pingpong[pp_idx & 1]; ++pp_idx;
            if (!pp || pp->count < size_t(n) * width) { PersistentAlloc keep; pp = std::make_unique<Device<float>>(size_t(n) * width); }
            ck(cudaMemcpyAsync(pp->p, residual->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
            residual = std::make_unique<Device<float>>(Device<float>::View{}, pp->p, size_t(n) * width);
            g_arena->used = base;
        };
        auto run_eager_layer = [&](int layer, int sl, int lp, bool cap_it) {
            self.layer_forward(layer, residual, n, dp.p, nullptr, experts, nullptr, nullptr,
                               tree_mode ? full_graphs.dpos_ptr() : nullptr, eager_dpos_max,
                               tree_mode ? full_graphs.d_par->p : nullptr, tree_mode ? full_graphs.d_dep->p : nullptr, sl, lp);
            finish_layer(layer, cap_it);
        };
        for (int l = 0; l < cs; ++l) run_eager_layer(l, l, 0, true);
        ck(cudaMemcpyAsync(self.loop_scratch.anchor->p, residual->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        for (int l = cs; l < ce; ++l) run_eager_layer(l, l, 0, false);
        ck(cudaMemcpyAsync(self.loop_scratch.mfirst->p, residual->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        ck(cudaMemcpyAsync(self.loop_scratch.mprev->p, residual->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        for (int p = 1; p < target_passes; ++p) {
            auto we_out = std::make_unique<Device<float>>(size_t(n) * width);
            lad->run_workspace_entry(cp.blas(), self.loop_scratch.anchor->p, residual->p, we_out->p, n, p, self.loop_scratch, nullptr);
            residual = std::move(we_out);
            const bool is_last = (p == target_passes - 1);
            for (int l = cs; l < ce; ++l) {
                const int ci = l - cs;
                if (ci < int(lad->mixers.size()) && lad->mixers[size_t(ci)].present && !lad->mixers[size_t(ci)].identity) {
                    auto mx_out = std::make_unique<Device<float>>(size_t(n) * width);
                    lad->run_cross_pass_mixer(cp.blas(), ci, residual->p, self.loop_scratch.mprev->p, mx_out->p, n, p, self.loop_scratch, nullptr);
                    residual = std::move(mx_out);
                }
                run_eager_layer(l, self.state_slot(l, p), p, is_last);
            }
            if (!is_last) ck(cudaMemcpyAsync(self.loop_scratch.mprev->p, residual->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        }
        if (need_think_mask) {
            const float * mref = (lad->cfg.loop_cd_ref == "prev") ? self.loop_scratch.mprev->p : self.loop_scratch.mfirst->p;
            auto cd_out = std::make_unique<Device<float>>(size_t(n) * width);
            lad->run_loop_cd(residual->p, mref, self.loop_scratch.think_mask->p, cd_out->p, n, target_passes, nullptr);
            residual = std::move(cd_out);
        }
        for (int l = ce; l < c.layers; ++l) run_eager_layer(l, l, 1, true);
    }
    if (dumping) dump.write(n, position + n);
    if (do_loop && !tree_mode) {
        std::vector<uint8_t> dummy(size_t(n), 1);
        self.think_tracker.eval(tokens.data(), n, dummy.data(), true, true);
    }
    position += n;
    if (cp.run.split && cp.run.head_only && !cp.run.last_rank && !cp.rt.rows_to_all)
        return std::make_unique<Device<float>>(size_t(h) * n);
    if (res_keep->count < size_t(n) * width) { PersistentAlloc keep; res_keep = std::make_unique<Device<float>>(size_t(n) * width); }
    ck(cudaMemcpyAsync(res_keep->p, residual->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
    Device<float> norm(size_t(width) * n);
    tqllm_cuda::hc_norm(residual->p, cp.dense_device("output_hc_norm.weight"), norm.p, h, c.hc, n, float(cp.epsilon), nullptr);
    auto out = std::make_unique<Device<float>>(size_t(h) * n);
    mix_device(cp, "output_hc_", norm.p, n, out->p, nullptr);
    return out;
}
}  // namespace

void DecodeModel::step_outer(const std::vector<std::vector<int>> & chunks, const std::function<void(size_t, const Device<float> &)> & done) {
    require(!chunks.empty() && !loop_on() && g_arena && !spec && !cp.rt.hot_map && !cp.run.split && !(cap_layers && cap_out), "layer-outer prefill: unsupported setup");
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
        if (prep.embedding.empty()) {
        std::vector<uint64_t> rows(tokens.begin(), tokens.end());
        prep.embedding = cp.file("token_embd.weight").gather_rows("token_embd.weight", rows);
    }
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

namespace {
struct FullMultiKey {
    int n, num_seqs, mode_tag;
    uint64_t segs_hash, buckets_hash, slot_sig, rec_sig;
    bool operator<(const FullMultiKey & o) const {
        return std::tie(n, num_seqs, mode_tag, segs_hash, buckets_hash, slot_sig, rec_sig) <
               std::tie(o.n, o.num_seqs, o.mode_tag, o.segs_hash, o.buckets_hash, o.slot_sig, o.rec_sig);
    }
    bool operator==(const FullMultiKey & o) const {
        return std::tie(n, num_seqs, mode_tag, segs_hash, buckets_hash, slot_sig, rec_sig) ==
               std::tie(o.n, o.num_seqs, o.mode_tag, o.segs_hash, o.buckets_hash, o.slot_sig, o.rec_sig);
    }
};

struct FullMultiGraphs {
    static constexpr int kMaxN = 64;
    static constexpr int kMaxSeqs = 16;
    static constexpr int kInInts = kMaxSeqs + kMaxSeqs * tqllm_cuda::kPleMetaInts + kMaxN;
    const Checkpoint * cp_ptr = nullptr;
    int epoch = -1;
    uint64_t kv_epoch = 0;
    const void * arena_base = nullptr;
    const __nv_bfloat16 * cap_ptr = nullptr;
    bool cap_next_attn = false;
    bool fail = false;
    std::unique_ptr<Device<float>> de, dp, out, res0, pp[2], head_out;
    std::unique_ptr<Device<int>> d_in;
    std::unique_ptr<Device<__half>> head_in;
    std::unique_ptr<Device<float>> head_scr;
    std::unique_ptr<Device<uint32_t>> d_verify_ids, head_arg_scr;
    int * h_in = nullptr;
    float * h_de = nullptr;
    uint32_t * h_verify_ids = nullptr;
    std::unique_ptr<tqllm_cuda::QsaBatchScratch> qsa_batch;
    std::map<FullMultiKey, cudaGraphExec_t> execs;
    std::vector<FullMultiKey> lru;
    std::map<FullMultiKey, std::vector<const DecodeModel *>> owners;
    int * d_pos_ptr() const { return d_in ? d_in->p : nullptr; }
    int * d_ple_meta_ptr(int q) const { return d_in ? d_in->p + kMaxSeqs + q * tqllm_cuda::kPleMetaInts : nullptr; }
    int * d_toks_ptr() const { return d_in ? d_in->p + kMaxSeqs * (1 + tqllm_cuda::kPleMetaInts) : nullptr; }
    int * h_pos_ptr() const { return h_in; }
    int * h_ple_meta_ptr(int q) const { return h_in + kMaxSeqs + q * tqllm_cuda::kPleMetaInts; }
    int * h_toks_ptr() const { return h_in + kMaxSeqs * (1 + tqllm_cuda::kPleMetaInts); }
    void ensure_in() {
        if (!d_in) d_in = std::make_unique<Device<int>>(kInInts);
        if (!h_in) ck(cudaHostAlloc(&h_in, size_t(kInInts) * sizeof(int), cudaHostAllocDefault));
    }
    void clear() {
        if (!execs.empty()) cudaDeviceSynchronize();
        for (auto & [k, exec] : execs) {
            if (exec) cudaGraphExecDestroy(exec);
        }
        execs.clear();
        lru.clear();
        owners.clear();
    }
    void touch_lru(const FullMultiKey & key) {
        for (auto it = lru.begin(); it != lru.end(); ++it)
            if (*it == key) { lru.erase(it); break; }
        lru.push_back(key);
    }
    void insert_exec(const FullMultiKey & key, cudaGraphExec_t exec, size_t cap) {
        if (auto it = execs.find(key); it != execs.end()) {
            if (it->second && it->second != exec) (void) cudaGraphExecDestroy(it->second);
            it->second = exec;
            touch_lru(key);
            return;
        }
        if (cap > 0) {
            while (execs.size() >= cap && !lru.empty()) {
                const FullMultiKey victim = lru.front();
                lru.erase(lru.begin());
                if (auto vit = execs.find(victim); vit != execs.end()) {
                    if (vit->second) (void) cudaGraphExecDestroy(vit->second);
                    execs.erase(vit);
                }
                owners.erase(victim);
            }
        }
        execs[key] = exec;
        touch_lru(key);
    }
    void release_buffers() {
        clear();
        qsa_batch.reset();
        de.reset(); dp.reset(); out.reset(); res0.reset(); head_out.reset();
        head_in.reset(); head_scr.reset(); d_verify_ids.reset(); head_arg_scr.reset(); d_in.reset();
        pp[0].reset(); pp[1].reset();
    }
    void release_owner(const DecodeModel * owner) {
        if (!owner || execs.empty()) return;
        std::vector<FullMultiKey> drop;
        for (const auto & [k, vec] : owners) {
            if (std::find(vec.begin(), vec.end(), owner) != vec.end()) drop.push_back(k);
        }
        if (drop.empty()) return;
        cudaDeviceSynchronize();
        for (const auto & k : drop) {
            if (auto it = execs.find(k); it != execs.end()) {
                if (it->second) cudaGraphExecDestroy(it->second);
                execs.erase(it);
            }
            for (auto lit = lru.begin(); lit != lru.end(); ++lit)
                if (*lit == k) { lru.erase(lit); break; }
            owners.erase(k);
        }
    }
    ~FullMultiGraphs() {
        clear();
        if (h_in) cudaFreeHost(h_in);
        if (h_de) cudaFreeHost(h_de);
        if (h_verify_ids) cudaFreeHost(h_verify_ids);
    }
} g_multi_graphs;

inline uint64_t hash_mix64(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}
}  // namespace

void release_multi_graphs(const DecodeModel * owner) { g_multi_graphs.release_owner(owner); }
void clear_multi_graphs_buffers() { g_multi_graphs.release_buffers(); g_multi_graphs.fail = false; }

std::vector<int> DecodeModel::read_multi_verify_ids(int count) const {
    ck(cudaStreamSynchronize(cudaStreamPerThread));
    std::vector<int> ids;
    ids.resize(size_t(count));
    for (int i = 0; i < count; ++i) ids[size_t(i)] = int(g_multi_graphs.h_verify_ids[i]);
    return ids;
}

std::unique_ptr<Device<float>> DecodeModel::step_multi(const std::vector<DecodeModel *> & ms, const std::vector<std::vector<int>> & toks, bool greedy_head) {
    for (auto * m : ms) m->join_accept();
    if (g_arena) g_arena->used = 0;
    ms[0]->last_multi_head_done = false;
    const bool use_gpu_ple = cp.run.owns_ple(c) && cp.gpu_ple_iq4nl() != nullptr;
    std::vector<Seg> segs; std::vector<uint64_t> rows, ple_rows; int n = 0;
    std::vector<std::vector<int>> ple_metas;
    if (use_gpu_ple) ple_metas.resize(ms.size(), std::vector<int>(tqllm_cuda::kPleMetaInts, 0));
    for (size_t i = 0; i < ms.size(); ++i) {
        DecodeModel & m = *ms[i]; const int nn = int(toks[i].size());
        m.spec_pos0 = m.position; m.spec_n = nn; m.spec_hist0 = m.history.size();
        segs.push_back({&m, n, nn, 0}); n += nn;
        rows.insert(rows.end(), toks[i].begin(), toks[i].end());
        if (use_gpu_ple) {
            const auto & htoks = m.history.tokens();
            const int tail_len = int(std::min<size_t>(htoks.size(), size_t(std::max(0, c.ple.ngram - 1))));
            ple_metas[i][0] = tail_len;
            for (int t = 0; t < tail_len; ++t) ple_metas[i][1 + t] = htoks[htoks.size() - 1 - size_t(t)];
            (void) m.history.append_batch(toks[i]);
        } else {
            const auto ids = m.history.append_batch(toks[i]); ple_rows.insert(ple_rows.end(), ids.begin(), ids.end());
        }
    }
    const int sparse_from = std::max(2048, cp.run.qsa_from);
    bool eligible = !tqllm::flashnext::eager_graph_debug() && !cp.run.split && !loop_on() && g_arena && !g_persistent && !cp.rt.hot_map &&
                    ms.size() >= 2 && ms.size() <= size_t(FullMultiGraphs::kMaxSeqs) && n >= 2 && n <= FullMultiGraphs::kMaxN;
    bool any_sparse = false;
    int max_seg_n = 0, max_kv_cap = 0, pos_bucket_max = 0;
    for (size_t i = 0; i < ms.size() && eligible; ++i) {
        DecodeModel & m = *ms[i]; const int nn = segs[i].n;
        if (m.position <= 0 || m.position + nn > m.kv_capacity || m.rope_mm || m.keep_embeddings || !m.spec) { eligible = false; break; }
        const bool sp = (m.position + nn > sparse_from);
        any_sparse = any_sparse || sp;
        const int pb = tqllm::flashnext::decode_pos_bucket_multi(m.position + nn, m.kv_capacity, sp);
        segs[i].pos_bucket = pb;
        pos_bucket_max = std::max(pos_bucket_max, pb);
        max_seg_n = std::max(max_seg_n, nn);
        max_kv_cap = std::max(max_kv_cap, m.kv_capacity);
    }
    static std::map<std::pair<const Checkpoint *, uint64_t>, int> multi_warmed;
    const bool use_gpu_embd = (cp.gpu_embd_q5k() != nullptr);
    const int emb_tag = (use_gpu_embd ? 0 : 1) | (use_gpu_ple ? 2 : 0);
    std::vector<float> embedding;
    auto gather_host_embedding = [&] {
        if (!use_gpu_embd && embedding.empty())
            embedding = cp.file("token_embd.weight").gather_rows("token_embd.weight", rows);
    };
    auto & gm = g_multi_graphs;
    if (gm.cp_ptr != &cp) {
        gm.release_buffers();
        gm.cp_ptr = &cp;
        gm.fail = false;
    }
    const bool warmed_ok = eligible && !gm.fail && (++multi_warmed[std::make_pair(&cp, cp.rt.bank_epoch)] >= 2);
    if (warmed_ok) {
        if (gm.epoch != cp.rt.bank_epoch || gm.kv_epoch != cp.rt.kv_epoch ||
            gm.arena_base != g_arena->base || gm.cap_ptr != cap_out || gm.cap_next_attn != cap_next_attn_mix) {
            gm.clear();
            gm.epoch = cp.rt.bank_epoch;
            gm.kv_epoch = cp.rt.kv_epoch;
            gm.arena_base = g_arena->base;
            gm.cap_ptr = cap_out;
            gm.cap_next_attn = cap_next_attn_mix;
        }
        static std::map<std::tuple<const void *, int, uint64_t>, std::pair<bool, bool>> banks_tc_cache;
        const auto bkey = std::make_tuple(&cp, n, cp.rt.bank_epoch);
        auto bit = banks_tc_cache.find(bkey);
        if (bit == banks_tc_cache.end()) {
            std::vector<int> slot_tmp;
            bool banks_ok = true;
            for (int l = 0; l < c.layers && banks_ok; ++l) {
                if (!experts.full_bank(l, slot_tmp) || !tqllm::flashnext::device_maps(n, c.topk, experts.slots(l), c.experts, true)) { banks_ok = false; break; }
                const Mat mg = experts.bank_mat(l, 0), mu = experts.bank_mat(l, 1), md = experts.bank_mat(l, 2);
                if (!mg.fmt->has_expert_matvec() || !mu.fmt->has_expert_matvec() || !md.fmt->has_expert_matvec()) { banks_ok = false; break; }
            }
            bool has_qsa_layer = false;
            for (int l = 0; l < c.layers; ++l)
                if (c.compress_ratios[size_t(l)] && cp.has_tensor("blk." + std::to_string(l) + ".indexer.k_proj.weight")) { has_qsa_layer = true; break; }
            const bool tc_ok = !has_qsa_layer || tqllm_cuda::qsa_tc_ok(cp.attention_heads, cp.attention_kvheads, cp.attention_dim);
            bit = banks_tc_cache.emplace(bkey, std::make_pair(banks_ok, tc_ok)).first;
        }
        bool ok = bit->second.first;
        if (ok && any_sparse && !bit->second.second) ok = false;
        const int slots_cnt = state_slots();
        std::vector<int> qsa_layers;
        for (int sl = 0; sl < slots_cnt; ++sl) {
            const int phys = phys_layer(sl);
            if (c.compress_ratios[size_t(phys)] && cp.has_tensor("blk." + std::to_string(phys) + ".indexer.k_proj.weight"))
                qsa_layers.push_back(sl);
        }
        for (size_t i = 0; i < ms.size() && ok; ++i) {
            DecodeModel & m = *ms[i]; const int nn = segs[i].n;
            for (int sl = 0; sl < slots_cnt && ok; ++sl) {
                const int phys = m.phys_layer(sl);
                if (!c.compress_ratios[size_t(phys)]) {
                    if (!m.rec[size_t(sl)].state || !m.rec[size_t(sl)].state2 || !m.rec[size_t(sl)].history || !m.rec[size_t(sl)].history2) ok = false;
                } else {
                    auto & a = m.att[size_t(sl)];
                    const int acap = kv_cap(a, m.kv_capacity);
                    const int tail_end = tqllm::flashnext::kv_step_rows_end(m.position, nn, acap);
                    const size_t k_rb = a.k ? a.k->bytes / size_t(acap) : 0;
                    const size_t v_rb = a.v ? a.v->bytes / size_t(acap) : 0;
                    if (a.k && a.v && a.len == m.position) kv_decode_tail_to_device(a, k_rb, v_rb, m.position, tail_end);
                    if (!a.k || !a.v || !a.k->range_on_device(k_rb, m.position, tail_end) ||
                        !a.v->range_on_device(v_rb, m.position, tail_end) || a.len != m.position) ok = false;
                }
            }
            for (int ql : qsa_layers) if (ok && !m.att[size_t(ql)].qsa) ok = false;
            if (ok && cp.run.owns_ple(c)) for (int pl : c.ple_layers) if (!m.ple_past[size_t(pl)]) ok = false;
        }
        if (ok) {
            for (size_t i = 0; i < ms.size(); ++i) {
                DecodeModel & m = *ms[i];
                for (int ql : qsa_layers) {
                    if (m.att[size_t(ql)].qsa->size() > m.position) m.att[size_t(ql)].qsa->truncate(m.position);
                    if (m.att[size_t(ql)].k && m.att[size_t(ql)].v && (m.att[size_t(ql)].k->any_host() || m.att[size_t(ql)].v->any_host()))
                        make_host_gather(cp, ql);
                }
            }
            uint64_t segs_hash = 0, buckets_hash = 0, slot_sig = 0, rec_sig = 0;
            for (size_t i = 0; i < ms.size(); ++i) {
                const DecodeModel & m = *ms[i]; const int nn = segs[i].n;
                segs_hash = hash_mix64(segs_hash, uint64_t(nn));
                buckets_hash = hash_mix64(buckets_hash, (uint64_t(segs[i].pos_bucket) << 1) | (m.position + nn > sparse_from ? 1ULL : 0ULL));
                slot_sig = hash_mix64(slot_sig, reinterpret_cast<uintptr_t>(&m));
                slot_sig = hash_mix64(slot_sig, m.graph_state_sig());
                for (int sl = 0; sl < slots_cnt; ++sl) {
                    const int phys = m.phys_layer(sl);
                    if (!c.compress_ratios[size_t(phys)]) {
                        rec_sig = hash_mix64(rec_sig, uintptr_t(m.rec[size_t(sl)].state->p));
                        rec_sig = hash_mix64(rec_sig, uintptr_t(m.rec[size_t(sl)].history->p));
                    }
                }
            }
            if (any_sparse && gm.qsa_batch) slot_sig = hash_mix64(slot_sig, uintptr_t(gm.qsa_batch.get()));
            const int mode_tag = (any_sparse ? 1 : 0) | ((greedy_head ? 1 : 0) << 1) | (emb_tag << 2);
            const FullMultiKey gkey{n, int(ms.size()), mode_tag, segs_hash, buckets_hash, slot_sig, rec_sig};

            auto stage_multi_inputs = [&] {
                for (size_t i = 0; i < ms.size(); ++i) {
                    gm.h_pos_ptr()[i] = ms[i]->position;
                    if (use_gpu_ple) {
                        int * hm = gm.h_ple_meta_ptr(int(i));
                        std::memcpy(hm, ple_metas[i].data(), size_t(tqllm_cuda::kPleMetaInts) * sizeof(int));
                    }
                }
                for (int t = 0; t < n; ++t) gm.h_toks_ptr()[t] = int(rows[size_t(t)]);
                if (!use_gpu_embd) {
                    gather_host_embedding();
                    if (gm.h_de) {
                        std::memcpy(gm.h_de, embedding.data(), embedding.size() * sizeof(float));
                        ck(cudaMemcpyAsync(gm.de->p, gm.h_de, embedding.size() * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
                    } else {
                        ck(cudaMemcpyAsync(gm.de->p, embedding.data(), embedding.size() * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
                    }
                }
                ck(cudaMemcpyAsync(gm.d_in->p, gm.h_in, size_t(FullMultiGraphs::kInInts) * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
                if (!use_gpu_ple && !ple_rows.empty()) {
                    const auto ple = cp.file("per_layer_token_embd.weight").gather_rows("per_layer_token_embd.weight", ple_rows);
                    if (gm.dp && gm.dp->count >= ple.size())
                        ck(cudaMemcpyAsync(gm.dp->p, ple.data(), ple.size() * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
                }
            };
            auto finish_multi_graph_step = [&] {
                ms[0]->last_multi_head_done = greedy_head;
                for (size_t i = 0; i < ms.size(); ++i) ms[i]->position += segs[i].n;
                return std::make_unique<Device<float>>(Device<float>::View{}, gm.out->p, size_t(n) * h);
            };
            auto prepare_qsa_for_step = [&] {
                for (size_t i = 0; i < ms.size(); ++i) {
                    DecodeModel & m = *ms[i]; const int nn = segs[i].n;
                    for (int ql : qsa_layers) {
                        m.att[size_t(ql)].qsa->reserve_dpos(nn, cudaStreamPerThread);
                        m.att[size_t(ql)].qsa->prepare_rope(tqllm::flashnext::graph_prepare_rope_last(m.position, nn, m.kv_capacity), cudaStreamPerThread);
                    }
                }
            };
            if (auto it = gm.execs.find(gkey); it != gm.execs.end()) {
                prepare_qsa_for_step();
                stage_multi_inputs();
                ck(cudaGraphLaunch(it->second, cudaStreamPerThread));
                gm.touch_lru(gkey);
                for (size_t i = 0; i < ms.size(); ++i) {
                    DecodeModel & m = *ms[i]; const int nn = segs[i].n;
                    for (int sl = 0; sl < slots_cnt; ++sl) {
                        const int phys = m.phys_layer(sl);
                        if (!c.compress_ratios[size_t(phys)]) {
                            std::swap(m.rec[size_t(sl)].history, m.rec[size_t(sl)].history2);
                            std::swap(m.rec[size_t(sl)].state, m.rec[size_t(sl)].state2);
                            m.rec[size_t(sl)].last_n = nn;
                        } else {
                            m.att[size_t(sl)].len += nn;
                            if (m.att[size_t(sl)].qsa) m.att[size_t(sl)].qsa->advance_dpos(nn);
                        }
                    }
                }
                return finish_multi_graph_step();
            }

            std::vector<std::vector<int>> saved_len(ms.size(), std::vector<int>(size_t(slots_cnt), 0));
            std::vector<std::vector<int>> saved_qsa(ms.size(), std::vector<int>(size_t(slots_cnt), 0));
            std::vector<std::vector<int>> saved_lastn(ms.size(), std::vector<int>(size_t(slots_cnt), 0));
            std::vector<std::vector<const void *>> saved_hist(ms.size(), std::vector<const void *>(size_t(slots_cnt), nullptr));
            std::vector<std::vector<const void *>> saved_state(ms.size(), std::vector<const void *>(size_t(slots_cnt), nullptr));
            for (size_t i = 0; i < ms.size(); ++i) {
                for (int sl = 0; sl < slots_cnt; ++sl) {
                    saved_len[i][size_t(sl)] = ms[i]->att[size_t(sl)].len;
                    saved_qsa[i][size_t(sl)] = ms[i]->att[size_t(sl)].qsa ? ms[i]->att[size_t(sl)].qsa->size() : 0;
                    saved_lastn[i][size_t(sl)] = ms[i]->rec[size_t(sl)].last_n;
                    saved_hist[i][size_t(sl)] = ms[i]->rec[size_t(sl)].history.get();
                    saved_state[i][size_t(sl)] = ms[i]->rec[size_t(sl)].state.get();
                }
            }
            cudaGraph_t cg = nullptr;
            cudaGraphExec_t exec = nullptr;
            bool exec_launched = false;
            struct ExecGuard {
                cudaGraphExec_t & e;
                bool & launched;
                ~ExecGuard() {
                    if (!e) return;
                    if (launched) (void) cudaStreamSynchronize(cudaStreamPerThread);
                    cudaGraphExecDestroy(e);
                }
            } exec_guard{exec, exec_launched};
            const size_t arena_used = g_arena->used;
            size_t mallocs0_cap = g_capture_mallocs;
            try {
            if (ok) {
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                    cudaGetLastError();
                    ok = false;
                } else if (free_b < tqllm::flashnext::full_step_graph_min_free_bytes()) {
                    ok = false;
                }
            }
            if (ok) {
                PersistentAlloc keep;
                if (!gm.de) gm.de = std::make_unique<Device<float>>(size_t(FullMultiGraphs::kMaxN) * h);
                if (!gm.dp) gm.dp = std::make_unique<Device<float>>(size_t(FullMultiGraphs::kMaxN) * h);
                if (!gm.out) gm.out = std::make_unique<Device<float>>(size_t(FullMultiGraphs::kMaxN) * h);
                if (!gm.res0) gm.res0 = std::make_unique<Device<float>>(size_t(FullMultiGraphs::kMaxN) * width);
                for (int p = 0; p < 2; ++p)
                    if (!gm.pp[p] || gm.pp[p]->count < size_t(FullMultiGraphs::kMaxN) * width)
                        gm.pp[p] = std::make_unique<Device<float>>(size_t(FullMultiGraphs::kMaxN) * width);
                gm.ensure_in();
                if (!use_gpu_embd && !gm.h_de) ck(cudaHostAlloc(&gm.h_de, size_t(FullMultiGraphs::kMaxN) * size_t(h) * sizeof(float), cudaHostAllocDefault));
                if (greedy_head) {
                    if (!gm.head_in || gm.head_in->count < size_t(FullMultiGraphs::kMaxN) * h) gm.head_in = std::make_unique<Device<__half>>(size_t(FullMultiGraphs::kMaxN) * h);
                    if (!gm.d_verify_ids) gm.d_verify_ids = std::make_unique<Device<uint32_t>>(FullMultiGraphs::kMaxN);
                    if (!gm.h_verify_ids) ck(cudaHostAlloc(&gm.h_verify_ids, size_t(FullMultiGraphs::kMaxN) * sizeof(uint32_t), cudaHostAllocDefault));
                    if (cp.head_argmax_uses_topk16()) {
                        const size_t scr_f = (tqllm_cuda::u4h_topk16_scratch_bytes(FullMultiGraphs::kMaxN) + 3) / 4;
                        if (!gm.head_scr || gm.head_scr->count < scr_f) gm.head_scr = std::make_unique<Device<float>>(scr_f);
                        cp.ensure_topk16_scratch(n);
                    } else {
                        if (!gm.head_out || gm.head_out->count < size_t(n) * size_t(cp.vocab_rows()))
                            gm.head_out = std::make_unique<Device<float>>(size_t(FullMultiGraphs::kMaxN) * size_t(cp.vocab_rows()));
                        if (!gm.head_arg_scr || gm.head_arg_scr->count < size_t(FullMultiGraphs::kMaxN) * 128 * 2)
                            gm.head_arg_scr = std::make_unique<Device<uint32_t>>(size_t(FullMultiGraphs::kMaxN) * 128 * 2);
                    }
                }
                for (size_t i = 0; i < ms.size(); ++i) {
                    DecodeModel & m = *ms[i]; const int nn = segs[i].n;
                    if (m.res_keep->count < size_t(nn) * width) m.res_keep = std::make_unique<Device<float>>(size_t(nn) * width);
                    for (int sl = 0; sl < slots_cnt; ++sl) {
                        const int phys = m.phys_layer(sl);
                        if (!c.compress_ratios[size_t(phys)]) {
                            auto & r = m.rec[size_t(sl)];
                            const int kh = cp.key_heads, vh = cp.value_heads, sd = cp.state_dim, ch = (2 * kh + vh) * sd;
                            auto grow = [](std::unique_ptr<Device<float>> & d, size_t cnt) { if (!d || d->count < cnt) d = std::make_unique<Device<float>>(cnt); };
                            grow(r.old_history, r.history->count);
                            grow(r.qkv_saved, size_t(std::max(nn, DecodeModel::FullStepGraphs::kMaxN)) * ch);
                            grow(r.conv_saved, size_t(std::max(nn, DecodeModel::FullStepGraphs::kMaxN)) * ch);
                            grow(r.a_saved, size_t(std::max(nn, DecodeModel::FullStepGraphs::kMaxN)) * vh);
                            grow(r.b_saved, size_t(std::max(nn, DecodeModel::FullStepGraphs::kMaxN)) * vh);
                            grow(r.replay_out, size_t(std::max(nn, DecodeModel::FullStepGraphs::kMaxN)) * vh * sd);
                        }
                        if (std::find(c.ple_layers.begin(), c.ple_layers.end(), phys) != c.ple_layers.end() && m.ple_past[size_t(sl)]) {
                            if (!m.ple_old[size_t(sl)]) m.ple_old[size_t(sl)] = std::make_unique<Device<float>>(m.ple_past[size_t(sl)]->count);
                            if (!m.ple_saved[size_t(sl)] || m.ple_saved[size_t(sl)]->count < size_t(nn) * width)
                                m.ple_saved[size_t(sl)] = std::make_unique<Device<float>>(size_t(nn) * width);
                        }
                    }
                }
                prepare_qsa_for_step();
                if (any_sparse) {
                    const int qb = std::max(max_seg_n, 8);
                    if (!gm.qsa_batch || gm.qsa_batch->max_queries < qb || gm.qsa_batch->max_blocks < (max_kv_cap + 3) / 4 || !gm.qsa_batch->lean) {
                        gm.qsa_batch.reset();
                        gm.qsa_batch = std::make_unique<tqllm_cuda::QsaBatchScratch>(qb, max_kv_cap, 4, 2048);
                    }
                    if (!gm.qsa_batch->lean) ok = false;
                }
                // recompute slot_sig if res_keep / buffers grew just above
                uint64_t sig2 = 0;
                for (size_t i = 0; i < ms.size(); ++i) {
                    sig2 = hash_mix64(sig2, reinterpret_cast<uintptr_t>(ms[i]));
                    sig2 = hash_mix64(sig2, ms[i]->graph_state_sig());
                }
                if (any_sparse && gm.qsa_batch) sig2 = hash_mix64(sig2, uintptr_t(gm.qsa_batch.get()));
                if (sig2 != slot_sig) ok = false;  // rare first growth: let this step run eager cleanly and next step capture
            }
            if (ok) {
                mallocs0_cap = g_capture_mallocs;
                ck(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
                {
                auto residual = std::make_unique<Device<float>>(Device<float>::View{}, gm.res0->p, size_t(width) * n);
                if (use_gpu_embd)
                    tqllm_cuda::fn_gather_q5k_rows_f32(cp.gpu_embd_q5k(), gm.d_toks_ptr(), gm.de->p, h, n, cp.gpu_embd_vocab(), nullptr);
                tqllm_cuda::hc_init(gm.de->p, residual->p, h, c.hc, n, nullptr);
                const float * dp_ptr = nullptr;
                if (use_gpu_ple) {
                    for (size_t i = 0; i < segs.size(); ++i)
                        tqllm_cuda::fn_gather_ple_iq4nl(cp.gpu_ple_iq4nl(), gm.d_ple_meta_ptr(int(i)),
                                                        gm.d_toks_ptr() + segs[i].off, gm.dp->p + size_t(segs[i].off) * h, cp.gpu_ple_hash(), segs[i].n, nullptr);
                    dp_ptr = gm.dp->p;
                } else if (cp.run.owns_ple(c)) {
                    dp_ptr = gm.dp->p;
                }
                const size_t base = g_arena->used;
                for (int layer = 0; layer < c.layers; ++layer) {
                    auto & pp = gm.pp[layer & 1];
                    ms[0]->layer_forward_step(layer, residual, n, dp_ptr, nullptr, experts, &segs, nullptr, true,
                                              gm.d_pos_ptr(), pos_bucket_max, pp->p, gm.qsa_batch.get(), nullptr, nullptr, layer, 0);
                    g_arena->used = base;
                }
                for (const auto & sg : segs)
                    ck(cudaMemcpyAsync(sg.m->res_keep->p, residual->p + size_t(sg.off) * width, size_t(sg.n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
                Device<float> norm(size_t(width) * n);
                tqllm_cuda::hc_norm(residual->p, cp.dense_device("output_hc_norm.weight"), norm.p, h, c.hc, n, float(cp.epsilon), nullptr);
                mix_device(cp, "output_hc_", norm.p, n, gm.out->p, nullptr);
                if (greedy_head) {
                    cp.head_argmax_into(gm.out->p, n, gm.head_in->p,
                                        gm.head_out ? gm.head_out->p : nullptr,
                                        gm.head_scr ? gm.head_scr->p : nullptr,
                                        gm.d_verify_ids->p,
                                        gm.head_arg_scr ? gm.head_arg_scr->p : nullptr);
                    ck(cudaMemcpyAsync(gm.h_verify_ids, gm.d_verify_ids->p, size_t(n) * sizeof(uint32_t), cudaMemcpyDeviceToHost, nullptr));
                }
                }
                ck(cudaStreamEndCapture(cudaStreamPerThread, &cg));
                ck(cudaGraphInstantiate(&exec, cg, 0));
                cudaGraphDestroy(cg); cg = nullptr;
                g_arena->used = arena_used;
            }
            } catch (const std::exception & e) {
                cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(cudaStreamPerThread, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
                    cudaGraph_t cap_cg = nullptr; (void) cudaStreamEndCapture(cudaStreamPerThread, &cap_cg);
                    if (cap_cg) cudaGraphDestroy(cap_cg);
                }
                if (cg) { cudaGraphDestroy(cg); cg = nullptr; }
                if (exec) { cudaGraphExecDestroy(exec); exec = nullptr; }
                cudaGetLastError();
                for (size_t i = 0; i < ms.size(); ++i) {
                    for (int sl = 0; sl < slots_cnt; ++sl) {
                        const int phys = ms[i]->phys_layer(sl);
                        if (!c.compress_ratios[size_t(phys)]) {
                            if (ms[i]->rec[size_t(sl)].history.get() != saved_hist[i][size_t(sl)])
                                std::swap(ms[i]->rec[size_t(sl)].history, ms[i]->rec[size_t(sl)].history2);
                            if (ms[i]->rec[size_t(sl)].state.get() != saved_state[i][size_t(sl)])
                                std::swap(ms[i]->rec[size_t(sl)].state, ms[i]->rec[size_t(sl)].state2);
                            ms[i]->rec[size_t(sl)].last_n = saved_lastn[i][size_t(sl)];
                        }
                        ms[i]->att[size_t(sl)].len = saved_len[i][size_t(sl)];
                        if (ms[i]->att[size_t(sl)].qsa && ms[i]->att[size_t(sl)].qsa->size() != saved_qsa[i][size_t(sl)])
                            ms[i]->att[size_t(sl)].qsa->truncate(saved_qsa[i][size_t(sl)]);
                    }
                }
                if (g_arena) g_arena->used = arena_used;
                if (std::strstr(e.what(), "out of memory")) {
                    gm.fail = true;
                    gm.release_buffers();
                }
                static int fg_log = 0;
                if (fg_log++ < 4) std::fprintf(stderr, "tqllm: multi-step graph capture fell back (%s)\n", e.what());
            }
            if (exec) {
                const bool keep = tqllm::flashnext::capture_cacheable(mallocs0_cap, g_capture_mallocs);
                if (tqllm::debug_on("graphs"))
                    std::fprintf(stderr, "tqllm: captured static multi-step graph n=%d seqs=%zu sparse=%d greedy=%d (%s, total %zu)\n",
                                 n, ms.size(), any_sparse ? 1 : 0, greedy_head ? 1 : 0,
                                 keep ? "kept" : "not kept: buffers outside the arena",
                                 gm.execs.size() + (keep ? 1 : 0));
                stage_multi_inputs();
                ck(cudaGraphLaunch(exec, cudaStreamPerThread));
                exec_launched = true;
                if (keep) {
                    const size_t raw_cap = tqllm::flashnext::resolve_graph_cache_cap(false);
                    const size_t cap = raw_cap > 0 ? std::min<size_t>(raw_cap, 16) : 16;
                    if (cap > 0 && gm.execs.size() >= cap) (void) cudaStreamSynchronize(cudaStreamPerThread);
                    gm.insert_exec(gkey, exec, cap);
                    std::vector<const DecodeModel *> own_list;
                    own_list.reserve(ms.size());
                    for (DecodeModel * m : ms) own_list.push_back(m);
                    gm.owners[gkey] = std::move(own_list);
                    exec = nullptr;
                } else {
                    ck(cudaStreamSynchronize(cudaStreamPerThread));
                    ck(cudaGraphExecDestroy(exec));
                    exec = nullptr;
                    gm.fail = true;
                }
                return finish_multi_graph_step();
            }
        }
    }
    if (g_arena) g_arena->used = 0;
    std::unique_ptr<Device<int>> d_toks;
    auto ensure_toks = [&] {
        if (!d_toks) {
            std::vector<int> h_toks(rows.begin(), rows.end());
            d_toks = std::make_unique<Device<int>>(size_t(n));
            d_toks->put(h_toks);
        }
        return d_toks->p;
    };
    std::unique_ptr<Device<float>> de;
    if (use_gpu_embd) {
        de = std::make_unique<Device<float>>(size_t(n) * h);
        tqllm_cuda::fn_gather_q5k_rows_f32(cp.gpu_embd_q5k(), ensure_toks(), de->p, h, n, cp.gpu_embd_vocab(), nullptr);
    } else {
        gather_host_embedding();
        de = std::make_unique<Device<float>>(embedding.size()); de->put(embedding);
    }
    auto residual = std::make_unique<Device<float>>(size_t(width) * n);
    tqllm_cuda::hc_init(de->p, residual->p, h, c.hc, n, nullptr);
    std::unique_ptr<Device<float>> dp_buf;
    std::vector<float> ple;
    const float * dp_ptr = nullptr;
    if (use_gpu_ple) {
        dp_buf = std::make_unique<Device<float>>(size_t(n) * h);
        Device<int> d_meta(ple_metas.size() * size_t(tqllm_cuda::kPleMetaInts));
        std::vector<int> flat_metas; flat_metas.reserve(ple_metas.size() * size_t(tqllm_cuda::kPleMetaInts));
        for (const auto & hm : ple_metas) flat_metas.insert(flat_metas.end(), hm.begin(), hm.end());
        d_meta.put(flat_metas);
        const int * toks_p = ensure_toks();
        for (size_t i = 0; i < segs.size(); ++i)
            tqllm_cuda::fn_gather_ple_iq4nl(cp.gpu_ple_iq4nl(), d_meta.p + i * size_t(tqllm_cuda::kPleMetaInts),
                                            toks_p + segs[i].off, dp_buf->p + size_t(segs[i].off) * h, cp.gpu_ple_hash(), segs[i].n, nullptr);
        dp_ptr = dp_buf->p;
    } else if (cp.run.owns_ple(c)) {
        ple = cp.file("per_layer_token_embd.weight").gather_rows("per_layer_token_embd.weight", ple_rows);
        dp_buf = std::make_unique<Device<float>>(ple.size()); dp_buf->put(ple);
        dp_ptr = dp_buf->p;
    }
    const size_t base = g_arena ? g_arena->used : 0;
    trunk_layers([&](int layer) {
                     layer_forward(layer, residual, n, dp_ptr, nullptr, experts, &segs);
                     if (g_arena) {
                         auto & pp = pingpong[layer & 1];
                         if (!pp || pp->count < size_t(n) * width) { PersistentAlloc keep; pp = std::make_unique<Device<float>>(size_t(n) * width); }
                         ck(cudaMemcpyAsync(pp->p, residual->p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
                         residual = std::make_unique<Device<float>>(Device<float>::View{}, pp->p, size_t(n) * width);
                         g_arena->used = base;
                     }
                 },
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

void DecodeModel::ple_gather_queued() {
    if (ple_queued_.empty()) return;
    if (!cp.run.owns_ple(c) || history.size() != ple_hist0_) { ple_clear(); return; }
    std::vector<int> all = ple_tokens_; all.insert(all.end(), ple_queued_.begin(), ple_queued_.end());
    const auto ids = history.peek_batch(all);  // the rows the block's append_batch will produce, the queued tokens' last
    const size_t per = ids.size() / all.size();
    std::vector<uint64_t> rows(ids.begin() + long(ple_tokens_.size() * per), ids.end());
    const auto got = cp.file("per_layer_token_embd.weight").gather_rows("per_layer_token_embd.weight", rows);
    ple_rows_.insert(ple_rows_.end(), got.begin(), got.end());
    ple_tokens_ = std::move(all); ple_queued_.clear();
}
// the gathered rows of the leading tokens of `tokens` when they were gathered for this history (rows moved out); 0 otherwise
size_t DecodeModel::ple_take(const std::vector<int> & tokens, size_t hist0, std::vector<float> & rows) {
    size_t k = 0;
    if (!ple_tokens_.empty() && hist0 == ple_hist0_ && ple_tokens_.size() <= tokens.size() &&
        std::equal(ple_tokens_.begin(), ple_tokens_.end(), tokens.begin())) {
        k = ple_tokens_.size(); rows = std::move(ple_rows_);
    }
    ple_clear();
    return k;
}

void DecodeModel::accept(int m) {
    accept_impl(*this, m, false);
}
void DecodeModel::accept_overlapped(int m) {
    accept_impl(*this, m, false, false, accept_stream);
}

void DecodeModel::accept_tree(const std::vector<int> & path, const std::vector<int> & tree_tokens) {
    const int n = spec_n, m = int(path.size());
    if (n <= 1 && m == 1 && path[0] == 0) return;
    require(spec && m >= 1 && m <= n && path[0] == 0, "accept_tree: invalid path");
    for (int i = 1; i < m; ++i)
        require(path[size_t(i)] > path[size_t(i - 1)] && path[size_t(i)] < n, "accept_tree: non-ascending path");
    bool contiguous = true;
    for (int i = 0; i < m; ++i) contiguous &= (path[size_t(i)] == i);
    if (!contiguous) {
        std::vector<tqllm_cuda::PathGather> g;
        std::vector<std::pair<void *, size_t>> unaligned;
        auto push_buf = [&](void * base, size_t row_bytes, int use_pos) {
            if (!base || row_bytes == 0) return;
            if ((row_bytes % 16) == 0) g.push_back({base, int64_t(row_bytes), use_pos});
            else unaligned.push_back({base, row_bytes});
        };
        const auto & kvf = kv_fmt(&cp);
        const size_t k_row = kvf.key_bytes(1, cp.attention_kvheads, cp.attention_dim);
        const size_t v_row = kvf.value_bytes(1, cp.attention_kvheads, cp.attention_dim);
        const size_t bf16_row = size_t(cp.attention_kvheads) * size_t(cp.attention_dim) * sizeof(__nv_bfloat16);
        const int max_col = path.back();
        const int slots = state_slots();
        for (int sl = 0; sl < slots; ++sl) {
            const int phys = phys_layer(sl);
            if (c.compress_ratios[size_t(phys)]) {
                const auto & a = att[size_t(sl)];
                if (a.k) push_buf(a.k->p, k_row, 1);
                if (a.v) push_buf(a.v->p, v_row, 1);
                if (tqllm::flashnext::accept_gather_dense_kv(spec_pos0, max_col, a.dense_read_cap, a.dense_alloc_cap)) {
                    if (a.dense_k) push_buf(a.dense_k->p, bf16_row, 1);
                    if (a.dense_v) push_buf(a.dense_v->p, bf16_row, 1);
                }
                if (a.ik_saved) push_buf(a.ik_saved->p, size_t(128) * sizeof(float), 0);
            } else {
                const auto & r = rec[size_t(sl)];
                if (r.qkv_saved) push_buf(r.qkv_saved->p, size_t(r.channels) * sizeof(float), 0);
                if (r.conv_saved) push_buf(r.conv_saved->p, size_t(r.channels) * sizeof(float), 0);
                if (r.a_saved) push_buf(r.a_saved->p, size_t(r.vh) * sizeof(float), 0);
                if (r.b_saved) push_buf(r.b_saved->p, size_t(r.vh) * sizeof(float), 0);
            }
            if (ple_saved[size_t(sl)]) push_buf(ple_saved[size_t(sl)]->p, size_t(width) * sizeof(float), 0);
        }
        if (res_keep) push_buf(res_keep->p, size_t(width) * sizeof(float), 0);
        if (cap_out && cap_stride > 0) push_buf(cap_out, size_t(cap_stride) * sizeof(__nv_bfloat16), 0);
        if (!g.empty()) {
            PersistentAlloc keep;
            if (!full_graphs.d_tcols) full_graphs.d_tcols = std::make_unique<Device<int>>(FullStepGraphs::kMaxN);
            if (!full_graphs.d_gdesc || full_graphs.d_gdesc->count < g.size())
                full_graphs.d_gdesc = std::make_unique<Device<tqllm_cuda::PathGather>>(g.size());
            ck(cudaMemcpyAsync(full_graphs.d_tcols->p, path.data(), size_t(m) * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
            ck(cudaMemcpyAsync(full_graphs.d_gdesc->p, g.data(), g.size() * sizeof(tqllm_cuda::PathGather), cudaMemcpyHostToDevice, cudaStreamPerThread));
            tqllm_cuda::gather_path(full_graphs.d_gdesc->p, int(g.size()), full_graphs.d_tcols->p, m, spec_pos0, cudaStreamPerThread);
        }
        for (const auto & [base, row_bytes] : unaligned) {
            char * p = static_cast<char *>(base);
            for (int d = 1; d < m; ++d) {
                const int col = path[size_t(d)];
                if (col != d) ck(cudaMemcpyAsync(p + size_t(d) * row_bytes, p + size_t(col) * row_bytes, row_bytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            }
        }
        if (cp.run.owns_ple(c) && int(tree_tokens.size()) == n) {
            history.rollback(spec_hist0);
            std::vector<int> win;
            win.reserve(size_t(m));
            for (int i = 0; i < m; ++i) win.push_back(tree_tokens[size_t(path[size_t(i)])]);
            (void) history.append_batch(win);
        }
    }
    if (loop_on()) {
        think_tracker.rollback(spec_hist0);
        if (int(tree_tokens.size()) == n) {
            std::vector<int> win;
            win.reserve(size_t(m));
            for (int i = 0; i < m; ++i) win.push_back(tree_tokens[size_t(path[size_t(i)])]);
            std::vector<uint8_t> dummy(size_t(m), 1);
            think_tracker.eval(win.data(), m, dummy.data(), true, true);
        }
    }
    if (!full_graphs.dpos_ptr()) {
        const int slots = state_slots();
        for (int sl = 0; sl < slots; ++sl) {
            const int phys = phys_layer(sl);
            if (c.compress_ratios[size_t(phys)] && att[size_t(sl)].qsa && att[size_t(sl)].ik_saved) {
                const float * knorm = cp.dense_device("blk." + std::to_string(phys) + ".indexer.k_norm.weight");
                att[size_t(sl)].qsa->append(att[size_t(sl)].ik_saved->p, m, knorm, cudaStreamPerThread);
            }
        }
        accept_impl(*this, m, true, false);
    } else {
        accept_impl(*this, m, true, true);
    }
}

namespace {
void append_commit_gdn_slots(std::vector<tqllm_cuda::ScatterItem> & dst, const DecodeModel & m, int l0, int l1) {
    for (int sl = l0; sl < l1; ++sl) {
        const auto & r = m.rec[size_t(sl)];
        if (r.state && r.state2) dst.push_back({reinterpret_cast<const char *>(r.state->p), reinterpret_cast<char *>(r.state2->p), r.state->count * sizeof(float)});
        if (r.history && r.history2) dst.push_back({reinterpret_cast<const char *>(r.history->p), reinterpret_cast<char *>(r.history2->p), r.history->count * sizeof(float)});
    }
}
void swap_back_gdn_slots(DecodeModel & m, int l0, int l1, bool conv_only) {
    for (int sl = l0; sl < l1; ++sl) {
        auto & r = m.rec[size_t(sl)];
        if (r.state && r.state2 && (!conv_only || r.conv_saved)) std::swap(r.state, r.state2);
        if (r.history && r.history2 && (!conv_only || (r.state && r.conv_saved))) std::swap(r.history, r.history2);
    }
}
void accept_impl(DecodeModel & self, int m, bool force_replay, bool append_qsa, cudaStream_t st) {
    self.join_accept(); self.ple_clear();
    const auto & cp = self.cp; const auto & c = self.c;
    const int width = self.width, n = self.spec_n, spec_pos0 = self.spec_pos0;
    const size_t spec_hist0 = self.spec_hist0;
    auto & spec = self.spec; auto & rec = self.rec; auto & att = self.att;
    auto & ple_past = self.ple_past; auto & ple_saved = self.ple_saved; auto & ple_old = self.ple_old;
    auto & accept_graphs = self.accept_graphs; auto & history = self.history; auto & position = self.position;
    if (!force_replay && m >= n) {
        if (!spec || n <= 1) return;
        std::vector<tqllm_cuda::ScatterItem> rows;
        append_commit_gdn_slots(rows, self, 0, self.state_slots());
        if (rows.empty()) return;
        const bool side = st != cudaStreamPerThread;
        if (side) { ck(cudaEventRecord(self.accept_fork, cudaStreamPerThread)); ck(cudaStreamWaitEvent(st, self.accept_fork, 0)); }
        tqllm_cuda::scatter_copy(rows.data(), int(rows.size()), st);
        if (side) { ck(cudaEventRecord(self.accept_done, st)); self.accept_pending = true; }
        swap_back_gdn_slots(self, 0, self.state_slots(), false);
        return;
    }
    if (force_replay && n <= 1) return;
    require(spec && m >= 1, "accept: speculative state was not recorded");
    const int slots = self.state_slots();
    struct QsaWork { int l; const float * knorm; };
    std::vector<QsaWork> qsa_work;
    const bool use_qsa_dpos = append_qsa && self.full_graphs.dpos_ptr();
    std::vector<const void *> akey;
    akey.reserve(size_t(slots) * 10 + 8);
    if (use_qsa_dpos) {
        akey.push_back(self.full_graphs.dpos_ptr());
        for (int sl = 0; sl < slots; ++sl) {
            const int phys = self.phys_layer(sl);
            if (c.compress_ratios[size_t(phys)] && att[size_t(sl)].qsa && att[size_t(sl)].ik_saved) {
                att[size_t(sl)].qsa->reserve_dpos(m, cudaStreamPerThread);
                const float2 * tab = att[size_t(sl)].qsa->prepare_rope(spec_pos0 + m, cudaStreamPerThread);
                const float * knorm = cp.dense_device("blk." + std::to_string(phys) + ".indexer.k_norm.weight");
                qsa_work.push_back({sl, knorm});
                akey.push_back(att[size_t(sl)].ik_saved->p);
                akey.push_back(knorm);
                akey.push_back(tab);
            }
        }
    }
    for (int sl = 0; sl < slots; ++sl) {
        const auto & r = rec[size_t(sl)];
        if (r.state && r.conv_saved) {
            akey.push_back(r.state->p); akey.push_back(r.state2->p);
            akey.push_back(r.history2->p); akey.push_back(r.old_history->p);
            akey.push_back(r.conv_saved->p); akey.push_back(r.a_saved->p);
            akey.push_back(r.b_saved->p); akey.push_back(r.qkv_saved->p);
            akey.push_back(r.replay_out->p);
        }
        if (ple_past[size_t(sl)] && ple_saved[size_t(sl)]) {
            akey.push_back(ple_past[size_t(sl)]->p); akey.push_back(ple_old[size_t(sl)]->p); akey.push_back(ple_saved[size_t(sl)]->p);
        }
    }
    const DecodeModel::AcceptGraphKey gkey{m, std::move(akey)};
    auto launch_accept_gpu = [&] {
        for (const auto & w : qsa_work)
            att[size_t(w.l)].qsa->append_dpos(att[size_t(w.l)].ik_saved->p, m, w.knorm, self.full_graphs.dpos_ptr(), spec_pos0, st);
        std::vector<tqllm_cuda::ScatterItem> rows;
        auto copy_row = [&](float * dst, const float * src, size_t count) {
            rows.push_back({reinterpret_cast<const char *>(src), reinterpret_cast<char *>(dst), count * sizeof(float)});
        };
        for (int layer = 0; layer < slots; ++layer) {
            auto & r = rec[layer];
            if (r.state && r.conv_saved) {
                const size_t ch = size_t(r.channels), taps1 = r.history->count / ch;  // (the saved buffers may be sized for a wider step)
                // rerun the same recurrence for m tokens from the pre-block state (bit-identical to a per-token state)
                tqllm_cuda::fn_gdn(r.conv_saved->p, r.a_saved->p, r.b_saved->p, r.neg_a, r.bias, r.state2->p, r.state2->p,
                                   r.replay_out->p, r.kh, r.vh, r.dim, m, r.eps, st, r.state_f16, cp.gdn_grouped_heads);
                for (size_t j = 0; j < taps1; ++j) {  // history = last taps-1 rows of (old history ++ block inputs[0..m))
                    const size_t row = size_t(m) + j;
                    const float * src = row < taps1 ? r.old_history->p + row * ch : r.qkv_saved->p + (row - taps1) * ch;
                    copy_row(r.history2->p + j * ch, src, ch);
                }
            }
            if (ple_past[layer] && ple_saved[layer]) {
                const size_t hist_rows = ple_past[layer]->count / size_t(width);
                for (size_t j = 0; j < hist_rows; ++j) {
                    const size_t row = size_t(m) + j;
                    const float * src = row < hist_rows ? ple_old[layer]->p + row * width : ple_saved[layer]->p + (row - hist_rows) * width;
                    copy_row(ple_past[layer]->p + j * width, src, size_t(width));
                }
            }
        }
        if (!rows.empty()) tqllm_cuda::scatter_copy(rows.data(), int(rows.size()), st);
    };
    const bool side = st != cudaStreamPerThread;
    if (side) { ck(cudaEventRecord(self.accept_fork, cudaStreamPerThread)); ck(cudaStreamWaitEvent(st, self.accept_fork, 0)); }
    accept_graphs.run_custom(
        st, gkey, 0u, 1u,
        [] {},
        [&](uint32_t) {
            struct QsaRestore {
                decltype(att) & a;
                const decltype(qsa_work) & qw;
                int pos0;
                ~QsaRestore() {
                    for (const auto & w : qw)
                        if (a[size_t(w.l)].qsa->size() > pos0) a[size_t(w.l)].qsa->truncate(pos0);
                }
            } qsa_restore{att, qsa_work, spec_pos0};
            launch_accept_gpu();
        },
        [&](auto && go, bool) {
            go();
            for (const auto & w : qsa_work) att[size_t(w.l)].qsa->advance_dpos(m);
        },
        [&] { launch_accept_gpu(); },
        cp.resident && !cp.cpu_q8_projection);
    if (side) { ck(cudaEventRecord(self.accept_done, st)); self.accept_pending = true; }
    swap_back_gdn_slots(self, 0, slots, true);
    for (int sl = 0; sl < slots; ++sl)
        if (sl < int(att.size()) && att[size_t(sl)].k) att[size_t(sl)].len = spec_pos0 + m;
    history.rollback(spec_hist0 + size_t(m));
    if (self.loop_on() && self.think_tracker.stack_state.size() > spec_hist0 + size_t(m))
        self.think_tracker.rollback(spec_hist0 + size_t(m));
    position = spec_pos0 + m;
}
}  // namespace

void DecodeModel::accept_multi(const std::vector<std::pair<DecodeModel *, int>> & accepts, bool overlapped) {
    for (const auto & [d, m] : accepts) d->join_accept();
    std::vector<std::pair<DecodeModel *, int>> back, full;  // sequences keeping < block vs full block
    for (const auto & [d, m] : accepts)
        if (m < d->spec_n) { require(d->spec && m >= 1, "accept: speculative state was not recorded"); back.push_back({d, m}); }
        else if (d->spec && d->spec_n > 1) full.push_back({d, m});
    auto fallback = [&] { for (const auto & [d, m] : accepts) if (overlapped) d->accept_overlapped(m); else d->accept(m); };
    if (back.size() < 2 || back.size() > size_t(tqllm_cuda::GdnSeqs::kMax)) { fallback(); return; }
    const DecodeModel & d0 = *back[0].first; const int layers = d0.state_slots();
    int rows = 0; for (const auto & [d, m] : back) rows += m;
    // GDN replay inputs: per layer the first m rows of each sequence's saved conv / a / b, gathered contiguously
    std::vector<size_t> base(size_t(layers), SIZE_MAX); size_t ws = 0, out = 0;
    for (int l = 0; l < layers; ++l) {
        int have = 0; for (const auto & [d, m] : back) have += d->rec[size_t(l)].state && d->rec[size_t(l)].conv_saved;
        if (have && have < int(back.size())) { fallback(); return; }
        if (!have) continue;
        const auto & r = d0.rec[size_t(l)];
        base[size_t(l)] = ws; ws += size_t(rows) * (size_t(r.channels) + 2 * size_t(r.vh)); out = std::max(out, size_t(rows) * r.vh * r.dim);
    }
    auto ensure_rt_f32 = [](float *& ptr, size_t & cap, size_t need) -> float * {
        if (cap < need) {
            if (ptr) { ck(cudaFree(ptr)); ptr = nullptr; cap = 0; }
            ck(cudaMalloc(reinterpret_cast<void **>(&ptr), std::max<size_t>(need, 1) * sizeof(float)));
            cap = std::max<size_t>(need, 1);
        }
        return ptr;
    };
    float * gathered_p = ensure_rt_f32(d0.cp.rt.accept_gathered, d0.cp.rt.accept_gathered_cap, ws);
    float * replay_p = ensure_rt_f32(d0.cp.rt.accept_replay, d0.cp.rt.accept_replay_cap, out);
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
                    float * cx = gathered_p + base[size_t(l)], * ca = cx + size_t(rows) * ch, * cb = ca + size_t(rows) * r.vh;
                    copy(r.conv_saved->p, cx + size_t(off) * ch, size_t(m) * ch);
                    copy(r.a_saved->p, ca + size_t(off) * r.vh, size_t(m) * r.vh);
                    copy(r.b_saved->p, cb + size_t(off) * r.vh, size_t(m) * r.vh);
                }
                for (size_t j = 0; j < taps1; ++j) {  // history = last taps-1 rows of (old history ++ block inputs[0..m))
                    const size_t row = size_t(m) + j;
                    copy(row < taps1 ? r.old_history->p + row * ch : r.qkv_saved->p + (row - taps1) * ch, r.history2->p + j * ch, ch);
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
        for (const auto & [df, mf] : full) { (void) mf; append_commit_gdn_slots(items, *df, l, l + 1); }
    }
    cudaStream_t st = cudaStreamPerThread;
    if (overlapped) {
        DecodeModel & host = *back[0].first;
        st = host.accept_stream;
        ck(cudaEventRecord(host.accept_fork, cudaStreamPerThread));
        ck(cudaStreamWaitEvent(st, host.accept_fork, 0));
    }
    tqllm_cuda::scatter_copy(items.data(), int(items.size()), st);
    for (int l = 0; l < layers; ++l) {
        if (base[size_t(l)] != SIZE_MAX) {
            const auto & r = d0.rec[size_t(l)];
            const size_t ch = size_t(r.channels);
            const float * cx = gathered_p + base[size_t(l)], * ca = cx + size_t(rows) * ch, * cb = ca + size_t(rows) * r.vh;
            tqllm_cuda::GdnSeqs seqs; seqs.f16 = r.state_f16; int off = 0;
            for (const auto & [d, m] : back) {
                auto & rq = d->rec[size_t(l)];
                seqs.off[seqs.count] = off; seqs.n[seqs.count] = m; seqs.state[seqs.count] = rq.state2->p; seqs.next[seqs.count] = rq.state2->p; ++seqs.count; off += m;
            }
            // rerun the same recurrence for m tokens from the pre-block state (bit-identical to fn_gdn per sequence)
            tqllm_cuda::fn_gdn_multi(cx, ca, cb, r.neg_a, r.bias, seqs, replay_p, r.kh, r.vh, r.dim, r.eps, st, d0.cp.gdn_grouped_heads);
        }
        for (const auto & [d, m] : back) if (l < int(d->att.size()) && d->att[size_t(l)].k) d->att[size_t(l)].len = d->spec_pos0 + m;
    }
    if (overlapped) {
        for (const auto & [d, m] : back) { ck(cudaEventRecord(d->accept_done, st)); d->accept_pending = true; }
        for (const auto & [df, mf] : full) { (void) mf; ck(cudaEventRecord(df->accept_done, st)); df->accept_pending = true; }
    }
    for (const auto & [d, m] : back) { (void) m; swap_back_gdn_slots(*d, 0, layers, true); }
    for (const auto & [df, mf] : full) { (void) mf; swap_back_gdn_slots(*df, 0, layers, false); }
    for (const auto & [d, m] : back) {
        d->history.rollback(d->spec_hist0 + size_t(m));
        if (d->loop_on() && d->think_tracker.stack_state.size() > d->spec_hist0 + size_t(m))
            d->think_tracker.rollback(d->spec_hist0 + size_t(m));
        d->position = d->spec_pos0 + m;
    }
}

std::vector<int> DecodeModel::self_draft(int first_token, int count, int draft_passes) {
    if (count <= 0) return {};
    const int base_layers = c.layers;
    const bool saved_spec = spec;
    const int saved_pos0 = spec_pos0, saved_n = spec_n;
    const size_t saved_hist0 = spec_hist0;
    set_spec(false);
    auto & bk = draft_backup;
    if (int(bk.rec_state.size()) != base_layers) {
        bk.rec_state.resize(size_t(base_layers));
        bk.rec_hist.resize(size_t(base_layers));
        bk.ple_bufs.resize(size_t(base_layers));
        bk.rec_state_ptr.resize(size_t(base_layers), nullptr);
        bk.rec_hist_ptr.resize(size_t(base_layers), nullptr);
        bk.att_len.resize(size_t(base_layers), 0);
        bk.rec_last_n.resize(size_t(base_layers), 0);
        bk.qsa_len.resize(size_t(base_layers), 0);
    }
    std::vector<tqllm_cuda::ScatterItem> save_items;
    {
        PersistentAlloc keep;
        for (int l = 0; l < base_layers; ++l) {
            bk.att_len[size_t(l)] = att[size_t(l)].len;
            bk.qsa_len[size_t(l)] = att[size_t(l)].qsa ? att[size_t(l)].qsa->size() : 0;
            bk.rec_last_n[size_t(l)] = rec[size_t(l)].last_n;
            bk.rec_state_ptr[size_t(l)] = rec[size_t(l)].state.get();
            bk.rec_hist_ptr[size_t(l)] = rec[size_t(l)].history.get();
            if (rec[size_t(l)].state) {
                if (!bk.rec_state[size_t(l)] || bk.rec_state[size_t(l)]->count < rec[size_t(l)].state->count)
                    bk.rec_state[size_t(l)] = std::make_unique<Device<float>>(rec[size_t(l)].state->count);
                save_items.push_back({reinterpret_cast<const char *>(rec[size_t(l)].state->p),
                                      reinterpret_cast<char *>(bk.rec_state[size_t(l)]->p),
                                      rec[size_t(l)].state->count * sizeof(float)});
            }
            if (rec[size_t(l)].history) {
                if (!bk.rec_hist[size_t(l)] || bk.rec_hist[size_t(l)]->count < rec[size_t(l)].history->count)
                    bk.rec_hist[size_t(l)] = std::make_unique<Device<float>>(rec[size_t(l)].history->count);
                save_items.push_back({reinterpret_cast<const char *>(rec[size_t(l)].history->p),
                                      reinterpret_cast<char *>(bk.rec_hist[size_t(l)]->p),
                                      rec[size_t(l)].history->count * sizeof(float)});
            }
            if (ple_past[size_t(l)]) {
                if (!bk.ple_bufs[size_t(l)] || bk.ple_bufs[size_t(l)]->count < ple_past[size_t(l)]->count)
                    bk.ple_bufs[size_t(l)] = std::make_unique<Device<float>>(ple_past[size_t(l)]->count);
                save_items.push_back({reinterpret_cast<const char *>(ple_past[size_t(l)]->p),
                                      reinterpret_cast<char *>(bk.ple_bufs[size_t(l)]->p),
                                      ple_past[size_t(l)]->count * sizeof(float)});
            }
        }
    }
    bk.hist_size = history.size();
    bk.pos = position;
    bk.think = think_tracker;
    if (!save_items.empty()) tqllm_cuda::scatter_copy(save_items.data(), int(save_items.size()), cudaStreamPerThread);

    std::vector<int> drafts;
    drafts.reserve(size_t(count));
    int cur = first_token;
    for (int i = 0; i < count; ++i) {
        if (position + 1 > kv_capacity) break;
        auto rows = step({cur}, nullptr, nullptr, /*greedy_head=*/true, draft_passes);
        int next = -1;
        if (last_step_head_done && full_graphs.h_verify_ids) {
            ck(cudaStreamSynchronize(cudaStreamPerThread));
            next = int(full_graphs.h_verify_ids[0]);
        } else {
            next = int(cp.head_argmax_rows(rows->p, 1)[0]);
        }
        drafts.push_back(next);
        cur = next;
    }

    std::vector<tqllm_cuda::ScatterItem> rest_items;
    for (int l = 0; l < base_layers; ++l) {
        if (rec[size_t(l)].state && rec[size_t(l)].state.get() != bk.rec_state_ptr[size_t(l)]) {
            std::swap(rec[size_t(l)].state, rec[size_t(l)].state2);
            std::swap(rec[size_t(l)].history, rec[size_t(l)].history2);
        }
        if (rec[size_t(l)].state && bk.rec_state[size_t(l)]) {
            rest_items.push_back({reinterpret_cast<const char *>(bk.rec_state[size_t(l)]->p),
                                  reinterpret_cast<char *>(rec[size_t(l)].state->p),
                                  rec[size_t(l)].state->count * sizeof(float)});
        }
        if (rec[size_t(l)].history && bk.rec_hist[size_t(l)]) {
            rest_items.push_back({reinterpret_cast<const char *>(bk.rec_hist[size_t(l)]->p),
                                  reinterpret_cast<char *>(rec[size_t(l)].history->p),
                                  rec[size_t(l)].history->count * sizeof(float)});
        }
        if (ple_past[size_t(l)] && bk.ple_bufs[size_t(l)]) {
            rest_items.push_back({reinterpret_cast<const char *>(bk.ple_bufs[size_t(l)]->p),
                                  reinterpret_cast<char *>(ple_past[size_t(l)]->p),
                                  ple_past[size_t(l)]->count * sizeof(float)});
        }
        att[size_t(l)].len = bk.att_len[size_t(l)];
        if (att[size_t(l)].qsa) {
            const int target_qsa = std::min(int(bk.qsa_len[size_t(l)]), bk.att_len[size_t(l)]);
            if (att[size_t(l)].qsa->size() > target_qsa) att[size_t(l)].qsa->truncate(target_qsa);
        }
        rec[size_t(l)].last_n = bk.rec_last_n[size_t(l)];
    }
    if (!rest_items.empty()) tqllm_cuda::scatter_copy(rest_items.data(), int(rest_items.size()), cudaStreamPerThread);
    history.rollback(bk.hist_size);
    position = bk.pos;
    think_tracker = bk.think;
    set_spec(saved_spec);
    spec_pos0 = saved_pos0;
    spec_n = saved_n;
    spec_hist0 = saved_hist0;
    return drafts;
}
