// Flash-Next decode: speculative MTP steps per slot and token selection.
#include "fn_engine.hpp"
#include "core/env_flags.hpp"
#include "core/pinned_host_cuda.hpp"
#include "fn_phases.hpp"
#include "token_sampling.hpp"
#include "constrained_pick.hpp"
#include <cstring>
#include <map>

namespace tqllm::flashnext {

namespace {
int presence_lastn_cfg() {
    static const int lastn = int(tqllm::env_int("TQFN_PRESENCE_LASTN", 64, 0, INT_MAX));
    return lastn;
}
int loop_break_cfg() {
    static const int m = int(tqllm::env_int("TQFN_LOOP_BREAK", 0, 0, int(kLoopBreakWindow)));
    return m;
}
}  // namespace

void FlashNextEngine::verify(const uint32_t * tokens, int n, uint32_t pos, uint32_t * next) {
    const auto lk = ep_lock();
    auto & checkpoint = *f_.cp;
    require(n > 0 && pos + uint32_t(n) <= slot_context(), "Flash-Next verify: block past the slot context");
    if (pos == 0 || !S().model_) {
        S().model_ = std::make_unique<DecodeModel>(checkpoint, *f_.fixtures, *f_.cache, size_t(slot_context()));
        S().model_->mtp_experts = f_.mtp_cache.get(); bind();
    }
    require(S().model_->position == int(pos), "Flash-Next verify: blocks must follow each other");
    if (g_arena) g_arena->used = 0;
    f_.cp->rt.rows_to_all = true;  // every rank reads the logits here
    auto rows = S().model_->step(std::vector<int>(tokens, tokens + n));
    f_.cp->rt.rows_to_all = false;
    const auto lg = checkpoint.head_logits_device(rows->p, n); const size_t V = lg.size() / size_t(n);
    { PersistentAlloc keep; if (!verify_logits_ || verify_logits_->count < lg.size()) verify_logits_ = std::make_unique<Device<float>>(lg.size()); }
    ck(cudaMemcpy(verify_logits_->p, lg.data(), lg.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (next) for (int i = 0; i < n; ++i) next[i] = uint32_t(std::max_element(lg.begin() + long(size_t(i) * V), lg.begin() + long(size_t(i + 1) * V)) - lg.begin() - long(size_t(i) * V));
}

const tqllm::TokenConstraint * FlashNextEngine::constraint_now() {
    auto & sl = S();
    if (!sl.con_from_) return nullptr;
    if (!sl.con_) { sl.con_ = sl.con_from_->clone(); sl.con_upto_ = 0; }
    for (; sl.con_upto_ < sl.out_.size(); ++sl.con_upto_)
        if (!sl.con_->accept(uint32_t(sl.out_[sl.con_upto_]))) throw tqllm::ConstraintError("the reply left its grammar");
    return sl.con_.get();
}

void FlashNextEngine::constrain_greedy(std::vector<int> & v, const float * rows, const int * block, const int * parents) {
    const auto * now = constraint_now();
    if (!now) return;
    tqllm::constrain_greedy_rows(v, *now, block, parents, [&](int i) {
        return f_.cp->head_logits_device(rows + size_t(i) * size_t(f_.cp->config.hidden), 1);
    });
}

std::vector<int> FlashNextEngine::pick(const float * rows, int n, const int * block, int64_t pos0, const std::vector<int> * drafts,
                                       const int * parents, const int * depths, std::vector<uint8_t> * loop_broke) {
    if (loop_broke) loop_broke->assign(size_t(n), 0);
    auto & checkpoint = *f_.cp;
    if (S().temp_ <= 0.f) {
        auto v = checkpoint.head_argmax_rows(rows, n);
        constrain_greedy(v, rows, block, parents);
        return v;
    }
    const auto * con = constraint_now();
    std::unique_ptr<tqllm::ConstraintRows> con_rows;
    if (con) con_rows = std::make_unique<tqllm::ConstraintRows>(*con, block, parents, n);
    std::vector<uint8_t> con_keep; std::vector<int> con_ids;
    // presence penalty: logit - presence for the tokens in the window (the output so far, then this block's drafts)
    const int lastn = presence_lastn_cfg();
    const bool pen = S().presence_ > 0.f;
    const double pen_f = pen ? std::exp(-double(S().presence_) / double(S().temp_)) : 1.0;
    std::vector<int> win;  // lastn > 0: the window's tokens before row 0
    if (pen && lastn == 0) {
        auto & sl = S();
        if (sl.pen_seen_.size() != size_t(vocab())) { sl.pen_seen_.assign(size_t(vocab()), 0); sl.pen_upto_ = 0; }
        for (; sl.pen_upto_ < sl.out_.size(); ++sl.pen_upto_) { const int t = sl.out_[sl.pen_upto_]; if (t >= 0 && size_t(t) < sl.pen_seen_.size()) sl.pen_seen_[size_t(t)] = 1; }
    } else if (pen) {
        const auto & o = S().out_;
        win.assign(o.end() - long(std::min(o.size(), size_t(lastn))), o.end());
    }
    std::vector<int> path;  // a tree row's own path, anchor first: its siblings are not in front of it
    auto penalized = [&](int row, int tok) {  // the window slides over the drafts in front of the row too
        if (parents ? presence_window_has(win, path.data(), int(path.size()) - 1, lastn, tok)
                    : presence_window_has(win, block, row, lastn, tok)) return true;
        return lastn == 0 && size_t(tok) < S().pen_seen_.size() && S().pen_seen_[size_t(tok)] != 0;
    };
    const int loop_break = con ? 0 : loop_break_cfg();  // a grammar decides alone: the guard could only bring back what it forbids
    std::vector<int> lb_z, lb_banned, lb_path;
    const bool graph_filtered = S().model_ && S().model_->last_step_sample_head_done &&
                                S().model_->full_graphs.out && rows == S().model_->full_graphs.out->p &&
                                n <= DecodeModel::FullStepGraphs::kMaxN;
    std::vector<std::vector<std::pair<float, int>>> fast_cands;
    if (graph_filtered) {
        ck(cudaStreamSynchronize(cudaStreamPerThread));
    } else {
        checkpoint.head_filter_exp_device(rows, n, S().temp_, 1e-7f, 4096, fast_cands);
    }
    std::vector<int> r(size_t(n), -1); std::vector<std::pair<float, int>> cand;
    for (int i = 0; i < n; ++i) {
        // row i is the draw after drafts[0, i): once a draft was not the draw, the later rows saw the wrong context
        if (drafts && i > 0 && (i - 1 >= int(drafts->size()) || r[size_t(i - 1)] != (*drafts)[size_t(i - 1)])) break;
        if (parents && i > 0 && r[size_t(parents[i])] != block[i]) continue;  // off the drawn path (a parent comes first)
        if (parents && pen) tree_ancestor_path(block, parents, i, path);
        cand.clear();
        bool already_sorted = false;
        if (graph_filtered) {
            auto & fg = S().model_->full_graphs;
            const int c = fg.h_filter_cnt[i];
            const int k_gpu = S().model_->last_step_sample_topk;
            if (c > 0 && c <= DecodeModel::FullStepGraphs::kSampleMaxCand) {
                if (k_gpu > 0 && fg.h_filter_topk) {
                    const int take = std::min(c, k_gpu);
                    const auto * src = fg.h_filter_topk + size_t(i) * size_t(DecodeModel::FullStepGraphs::kSampleTopkMax);
                    cand.resize(size_t(take));
                    for (int j = 0; j < take; ++j) cand[size_t(j)] = {src[j].p, src[j].id};
                    already_sorted = true;
                } else {
                    ck(cudaMemcpyAsync(fg.h_filter_cand,
                                       fg.d_filter_cand->p + size_t(i) * size_t(DecodeModel::FullStepGraphs::kSampleMaxCand),
                                       size_t(c) * sizeof(tqllm_cuda::FilterCand), cudaMemcpyDeviceToHost, cudaStreamPerThread));
                    ck(cudaStreamSynchronize(cudaStreamPerThread));
                    cand.resize(size_t(c));
                    for (int j = 0; j < c; ++j) cand[size_t(j)] = {fg.h_filter_cand[j].p, fg.h_filter_cand[j].id};
                }
            }
        } else {
            cand = std::move(fast_cands[size_t(i)]);
        }
        std::vector<float> row_lg;
        auto ensure_row_logits = [&]() -> const std::vector<float> & {
            if (row_lg.empty()) {
                if (graph_filtered && S().model_->full_graphs.head_out) {
                    const size_t V = size_t(checkpoint.vocab_rows());
                    row_lg.resize(V);
                    ck(cudaMemcpyAsync(row_lg.data(), S().model_->full_graphs.head_out->p + size_t(i) * V,
                                       V * sizeof(float), cudaMemcpyDeviceToHost, cudaStreamPerThread));
                    ck(cudaStreamSynchronize(cudaStreamPerThread));
                } else {
                    row_lg = checkpoint.head_logits_device(rows + size_t(i) * size_t(checkpoint.config.hidden), 1);
                }
            }
            return row_lg;
        };
        if (con) {  // the allowed candidates only; rebuilt from the logits when the 1e-7 filter may have cut some that count
            const auto * st = con_rows->row(i);
            if (!st) continue;  // behind a forbidden draft (batched slots draw every row): never read
            con_ids.clear(); for (auto & c : cand) con_ids.push_back(c.second);
            con_keep.assign(cand.size(), 0);
            st->allowed(con_ids.data(), con_ids.size(), con_keep.data());
            size_t w = 0; float top = 0.f;
            for (size_t j = 0; j < cand.size(); ++j) if (con_keep[j]) { top = std::max(top, cand[j].first); cand[w++] = cand[j]; }
            cand.resize(w);
            if (top < 1e-3f) {
                const auto best = tqllm::allowed_top(*st, ensure_row_logits(), 16.f * S().temp_);
                if (best.empty()) throw tqllm::ConstraintError("the grammar allows no token here");
                cand.clear();
                for (auto & b : best) cand.push_back({std::exp((b.first - best[0].first) / S().temp_), b.second});
                already_sorted = false;
            }
        }
        if (cand.empty()) {  // more candidates than the filter returns (a flat row): this row's logits on the host
            const auto & lg = ensure_row_logits();
            const size_t V = lg.size(); float mx = lg[0]; for (size_t v = 1; v < V; ++v) mx = std::max(mx, lg[v]);
            for (size_t v = 0; v < V; ++v) { const float p = std::exp((lg[v] - mx) / S().temp_); if (p > 1e-9f) cand.push_back({p, int(v)}); }
            already_sorted = false;
        }
        if (pen) {
            for (auto & c : cand) if (penalized(block ? i : 0, c.second)) c.first = float(double(c.first) * pen_f);
            already_sorted = false;
        }
        if (loop_break > 0) {
            const int row_idx = block ? i : 0;
            const int * row_drafts = nullptr;
            size_t row_draft_n = 0;
            if (block && row_idx > 0) {
                if (parents) {
                    const std::vector<int> & lb_src = pen ? path : lb_path;
                    if (!pen) tree_ancestor_path(block, parents, row_idx, lb_path);
                    if (lb_src.size() > 1) { row_drafts = lb_src.data() + 1; row_draft_n = lb_src.size() - 1; }
                } else {
                    row_drafts = block + 1;
                    row_draft_n = size_t(row_idx);
                }
            }
            loop_break_banned(S().out_.data(), S().out_.size(), row_drafts, row_draft_n, loop_break, lb_z, lb_banned);
            const auto f = filter_loop_banned(cand, lb_banned);
            if (f.dropped) {
                bool broke = !f.needs_rebuild;
                if (f.needs_rebuild) {
                    const auto & lg = ensure_row_logits();
                    std::vector<std::pair<float, int>> rebuilt;
                    if (rebuild_loop_filtered_logits(lg.data(), lg.size(), S().temp_, S().presence_, lb_banned,
                                                     [&](int tok) { return pen && penalized(row_idx, tok); }, rebuilt)) {
                        cand.swap(rebuilt);
                        already_sorted = false;
                        broke = true;
                    }
                }
                if (broke) {
                    if (loop_broke) (*loop_broke)[size_t(i)] = 1;
                    else ++S().loop_breaks_;
                }
            }
        }
        if (!already_sorted) {
            auto cmp = [](auto a, auto b) { return a.first > b.first || (a.first == b.first && a.second < b.second); };
            if (S().top_k_ > 0 && int(cand.size()) > S().top_k_) {
                std::partial_sort(cand.begin(), cand.begin() + S().top_k_, cand.end(), cmp);
                cand.resize(size_t(S().top_k_));
            } else {
                std::sort(cand.begin(), cand.end(), cmp);
            }
        } else if (S().top_k_ > 0 && int(cand.size()) > S().top_k_) {
            cand.resize(size_t(S().top_k_));
        }
        double total = 0; for (auto & c : cand) total += c.first;
        if (S().top_p_ < 1.f) { double acc = 0; size_t keep = 0; for (; keep < cand.size(); ++keep) { acc += cand[keep].first / total; if (acc >= S().top_p_) { ++keep; break; } }
                            cand.resize(std::max<size_t>(1, std::min(keep, cand.size()))); total = 0; for (auto & c : cand) total += c.first; }
        // Gumbel-max over the kept candidates: an exact sample of their renormalised probabilities, and a function of
        // (seed, output index) only, so the draw does not depend on what was drafted (token_sampling.hpp)
        const uint32_t idx = pos0 >= 0 ? pick_draw_index(pos0, depths, i) : 0x80000000u + S().loose_draws_++;
        const uint64_t key = tqllm::gumbel_key(S().seed_, idx);
        double best = -std::numeric_limits<double>::infinity(); r[size_t(i)] = cand.front().second;
        for (auto & c : cand) {
            const double sc = std::log(double(c.first)) + tqllm::gumbel(key, uint32_t(c.second));
            if (sc > best || (sc == best && c.second < r[size_t(i)])) { best = sc; r[size_t(i)] = c.second; }
        }
    }
    return r;
}

// TQLLM_DEBUG=steptrace: one line per decode step: slots in the step, drafts, decode layers on the waves path, fewest bank
// slots, then per slot its output length after the step and the tokens it accepted (an np N run against np 1 finds the
// first step whose tokens differ and what that step did differently)
void FlashNextEngine::trace_step(int slots, int drafts, const std::vector<std::pair<size_t, std::vector<int>>> & per_slot, const std::vector<int> & slot_ids) {
    static const bool on = tqllm::debug_on("steptrace");
    if (on) {
        static uint64_t n = 0; static size_t inst0 = 0;
        static auto t_last = std::chrono::steady_clock::now();
        const auto now = std::chrono::steady_clock::now(); const size_t inst = decode_graph_instantiations();
        char ms[32]; std::snprintf(ms, sizeof ms, "%.2f", std::chrono::duration<double, std::milli>(now - t_last).count());
        // ms: wall time since the previous trace line (the first step of a request includes the time before it); plain: graph-path
        // layer calls run without a graph (warm-up); inst: graph execs instantiated
        std::string line = "STEPTRACE " + std::to_string(++n) + " slots " + std::to_string(slots) + " drafts " + std::to_string(drafts) +
                           " waves " + std::to_string(f_.cp->rt.trace_waves) + " minslots " + std::to_string(f_.cp->rt.trace_min_slots) +
                           " ms " + ms + " plain " + std::to_string(f_.cp->rt.trace_plain) + " inst " + std::to_string(inst - inst0);
        // miss / miss_mb / drip_mb: this rank's demand misses and their H2D bytes, and the bytes queued experts dripped back
        static uint64_t miss0 = 0, mb0 = 0, pf0 = 0; const auto cs = f_.cache->stats();
        char mx[96]; std::snprintf(mx, sizeof mx, " miss %llu miss_mb %.0f drip_mb %.0f", (unsigned long long) (cs.misses - miss0),
                                   (cs.miss_copy_bytes - mb0) / 1048576.0, (cs.pf_copy_bytes - pf0) / 1048576.0);
        line += mx; miss0 = cs.misses; mb0 = cs.miss_copy_bytes; pf0 = cs.pf_copy_bytes;
        t_last = now; inst0 = inst;
        for (size_t i = 0; i < per_slot.size(); ++i) { const auto & [len, toks] = per_slot[i]; line += " |s" + std::to_string(i < slot_ids.size() ? slot_ids[i] : -1) + ":" + std::to_string(len); for (int t : toks) line += " " + std::to_string(t); }
        std::fprintf(stderr, "%s\n", line.c_str());
    }
    f_.cp->rt.trace_waves = 0; f_.cp->rt.trace_min_slots = 1 << 30; f_.cp->rt.trace_plain = 0;
}
// a finished request's prompt + output becomes copy history for the next ones (the last 4, at most 32K tokens each)
void FlashNextEngine::remember_copy(SlotState & sl) {
    auto & c = sl.ctx_;
    if (sl.mk_guard_.active() || !tqllm::flashnext::keep_copy_history(f_.cp->run.exact, f_.cp->run.draft_history)) { c.clear(); sl.ctx_index_.reset(); return; } c.insert(c.end(), sl.out_.begin() + long(std::min(c.size() - sl.plen_, sl.out_.size())), sl.out_.end());
    bool trimmed = false;
    if (c.size() > (size_t(32) << 10)) { c.erase(c.begin(), c.end() - long(size_t(32) << 10)); trimmed = true; }
    if (trimmed) sl.ctx_index_.reset();
    else sl.ctx_index_.sync(c);
    copy_history_.push_back({std::move(c), std::move(sl.ctx_index_)});
    c.clear(); sl.ctx_index_.reset();
    if (copy_history_.size() > 4) copy_history_.erase(copy_history_.begin());
}
tqllm::Dflash2Drafter::EmbedFn FlashNextEngine::dfl_embed() {
    return [this](const std::vector<uint32_t> & toks, __nv_bfloat16 * out, cudaStream_t s) {
        if (toks.empty()) return;
        const size_t H = size_t(f_.cp->config.hidden);
        if (const uint8_t * tbl = f_.cp->gpu_embd()) {
            if (!f_.dfl_ids_h2d_done) ck(cudaEventCreateWithFlags(&f_.dfl_ids_h2d_done, cudaEventDisableTiming));
            if (!f_.dfl_ids_kern_done) ck(cudaEventCreateWithFlags(&f_.dfl_ids_kern_done, cudaEventDisableTiming));
            ck(cudaEventSynchronize(f_.dfl_ids_h2d_done));
            if (f_.dfl_h_ids_cap < toks.size()) {
                if (f_.dfl_h_ids) { ck(cudaFreeHost(f_.dfl_h_ids)); f_.dfl_h_ids = nullptr; f_.dfl_h_ids_cap = 0; }
                ck(tqllm::pin_host(reinterpret_cast<void **>(&f_.dfl_h_ids), toks.size() * sizeof(int)));
                f_.dfl_h_ids_cap = toks.size();
            }
            if (f_.dfl_d_ids_cap < toks.size()) {
                ck(cudaEventSynchronize(f_.dfl_ids_kern_done));
                if (f_.dfl_d_ids) { ck(cudaFree(f_.dfl_d_ids)); f_.dfl_d_ids = nullptr; f_.dfl_d_ids_cap = 0; }
                ck(cudaMalloc(reinterpret_cast<void **>(&f_.dfl_d_ids), toks.size() * sizeof(int)));
                f_.dfl_d_ids_cap = toks.size();
            }
            for (size_t i = 0; i < toks.size(); ++i) f_.dfl_h_ids[i] = int(toks[i]);
            ck(cudaStreamWaitEvent(s, f_.dfl_ids_kern_done, 0));
            ck(cudaMemcpyAsync(f_.dfl_d_ids, f_.dfl_h_ids, toks.size() * sizeof(int), cudaMemcpyHostToDevice, s));
            ck(cudaEventRecord(f_.dfl_ids_h2d_done, s));
            tqllm_cuda::fn_gather_embd_rows_bf16(f_.cp->gpu_embd_type(), tbl, f_.dfl_d_ids, out, int(H), int(toks.size()), f_.cp->gpu_embd_vocab(), s);
            ck(cudaEventRecord(f_.dfl_ids_kern_done, s));
            return;
        }
        static std::map<const void *, std::pair<uint32_t, std::unique_ptr<Device<__nv_bfloat16>>>> mask_cache;
        static __nv_bfloat16 * h_anchor = nullptr;
        static size_t h_cap = 0;
        static cudaEvent_t emb_h2d_done = nullptr;
        if (!emb_h2d_done) ck(cudaEventCreateWithFlags(&emb_h2d_done, cudaEventDisableTiming));
        auto ensure_h = [&](size_t need) {
            if (h_cap < need) {
                ck(cudaEventSynchronize(emb_h2d_done));
                if (h_anchor) ck(cudaFreeHost(h_anchor));
                ck(tqllm::pin_host(reinterpret_cast<void **>(&h_anchor), need * sizeof(__nv_bfloat16)));
                h_cap = need;
            } else {
                ck(cudaEventSynchronize(emb_h2d_done));
            }
        };
        std::vector<size_t> diff_idx;
        if (toks.size() <= 1) {
            if (!toks.empty()) diff_idx.push_back(0);
        } else {
            for (size_t j = 0; j < toks.size(); ++j) if (toks[j] != toks[1]) diff_idx.push_back(j);
        }
        if (toks.size() <= 1 || diff_idx.size() * 2 <= toks.size()) {
            if (toks.size() > 1) {
                auto & mc = mask_cache[f_.cp.get()];
                const size_t total = toks.size() * H;
                if (!mc.second || mc.first != toks[1] || mc.second->count < total) {
                    PersistentAlloc keep;
                    const std::vector<uint64_t> mrow{uint64_t(toks[1])};
                    const auto em = f_.cp->file("token_embd.weight").gather_rows("token_embd.weight", mrow);
                    std::vector<__nv_bfloat16> mbf(total);
                    for (size_t i = 0; i < H; ++i) mbf[i] = __float2bfloat16_rn(em[i]);
                    for (size_t j = 1; j < toks.size(); ++j)
                        std::memcpy(mbf.data() + j * H, mbf.data(), H * sizeof(__nv_bfloat16));
                    mc.second = std::make_unique<Device<__nv_bfloat16>>(total);
                    mc.second->put(mbf);
                    mc.first = toks[1];
                }
                ck(cudaMemcpyAsync(out, mc.second->p, total * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, s));
            }
            if (!diff_idx.empty()) {
                std::vector<uint64_t> d_rows(diff_idx.size());
                for (size_t k = 0; k < diff_idx.size(); ++k) d_rows[k] = uint64_t(toks[diff_idx[k]]);
                const auto ed = f_.cp->file("token_embd.weight").gather_rows("token_embd.weight", d_rows);
                ensure_h(diff_idx.size() * H);
                for (size_t i = 0; i < ed.size(); ++i) h_anchor[i] = __float2bfloat16_rn(ed[i]);
                for (size_t k = 0; k < diff_idx.size(); ++k)
                    ck(cudaMemcpyAsync(out + diff_idx[k] * H, h_anchor + k * H, H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, s));
                ck(cudaEventRecord(emb_h2d_done, s));
            }
        } else {
            std::vector<uint64_t> rows(toks.size());
            for (size_t j = 0; j < toks.size(); ++j) rows[j] = uint64_t(toks[j]);
            const auto e = f_.cp->file("token_embd.weight").gather_rows("token_embd.weight", rows);
            ensure_h(e.size());
            for (size_t i = 0; i < e.size(); ++i) h_anchor[i] = __float2bfloat16_rn(e[i]);
            ck(cudaMemcpyAsync(out, h_anchor, e.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, s));
            ck(cudaEventRecord(emb_h2d_done, s));
        }
    };
}
tqllm::Dflash2Drafter::HeadFn FlashNextEngine::dfl_head() {
    return [this](const __nv_bfloat16 * x, int n, float * logits, cudaStream_t s) { f_.cp->draft_head_logits_bf16(x, n, logits, s); };
}
namespace {
// head_only (--split layer, one sequence): the last rank's ints (a draft block, picked tokens: at most 63) on every rank
void from_head(FnConfig & run, std::vector<int> & v) {
    int buf[64] = {};
    buf[0] = int(v.size());
    require(v.size() < 64, "--split layer: a block of more than 63 tokens");
    std::copy(v.begin(), v.end(), buf + 1);
    DecodeModel::split_from_last(*run.split, buf, 64);
    require(buf[0] >= 0 && buf[0] < 64, "--split layer: invalid token count from head rank");
    v.assign(buf + 1, buf + 1 + buf[0]);
}
}  // namespace
// TQFN_KV_GROW_REPLY: before a step that could write past the sequence's K/V capacity, grow it in place (grow_kept: VMM
// pages mapped after the written ones, the indexers copied, the step graphs captured again). Every rank decides on the
// same position, capacity and draft bound, and keeps the grown capacity only when all of them grew. When the memory does
// not hold it the reply ends where the capacity does (finish reason length) instead of failing the step.
bool FlashNextEngine::grow_reply(SlotState & sl) {
    if (!tqllm::flashnext::kv_grow_reply_on() || !sl.model_ || sl.model_->rope_mm || sl.done_) return true;
    auto & m = *sl.model_;
    const bool mk_active = sl.mk_guard_.active();
    const size_t ahead = size_t(std::max(0, f_.drafts)) + 1, pos = size_t(m.position), cap = size_t(m.kv_capacity);
    const size_t remaining = sl.generate_ > int(sl.out_.size()) ? size_t(sl.generate_ - int(sl.out_.size())) : 0;
    const size_t rows = tqllm::flashnext::reply_grow_rows(pos, ahead, remaining, cap, size_t(slot_context()));
    size_t mtp_rows = 0;
    if (mk_active && !sl.mk_no_spec_) {
        const size_t mk_pos = size_t(sl.mk_guard_.injected_prefix_end());
        const size_t mtp_limit = size_t(slot_context()) > mk_pos ? size_t(slot_context()) - mk_pos : 0;
        const size_t mtp_cap = size_t(kv_cap(m.mtp_att, m.kv_capacity));
        mtp_rows = tqllm::flashnext::reply_grow_rows(size_t(m.mtp_att.len), ahead, remaining, mtp_cap, mtp_limit);
    }
    if (!rows && !mtp_rows) return true;
    const size_t target_rows = rows ? rows : cap;
    const size_t target_mtp = mk_active ? (mtp_rows ? mtp_rows : size_t(kv_cap(m.mtp_att, m.kv_capacity))) : 0;
    int ok = grow_kept(m, target_rows, false, target_mtp) ? 1 : 0;
    if (f_.cp->run.split) DecodeModel::split_min(*f_.cp->run.split, &ok);
    if (ok) {
        std::fprintf(stderr, "tqllm: reply K/V grown from %zu to %d rows at position %zu\n", cap, m.kv_capacity, pos);
        return true;
    }
    // a rank that grew keeps the larger buffers; the reply stops at the capacity every rank holds
    const size_t left_trunk = tqllm::flashnext::reply_tokens_left(pos, ahead, cap);
    const size_t left = (mk_active && !sl.mk_no_spec_)
        ? std::min(left_trunk, tqllm::flashnext::reply_tokens_left(size_t(m.mtp_att.len), ahead, size_t(kv_cap(m.mtp_att, m.kv_capacity))))
        : left_trunk;
    sl.generate_ = std::min(sl.generate_, int(sl.out_.size() + left));
    std::fprintf(stderr, "tqllm: reply K/V could not grow past %zu rows: the reply ends after %zu more tokens\n", cap, left);
    return false;
}

bool FlashNextEngine::spec_advance() try {
    const auto lk = ep_lock();
    if (S().model_ && S().model_->mtp_pending) S().d1_ = S().model_->mtp_batch_end();
    if (S().done_) return false;
    grow_reply(S());
    if (S().steps_ == 8 && tqllm::debug_on("mem")) ledger("decode step 8");
    bind();
    const DecodeModel::RopeScope rope_scope(S().model_.get());  // an image prompt's M-RoPE positions
    refill_borrowed();  // no-op unless an earlier refill ran out of memory
    const auto refill_pol = select_refill_policy(bool(f_.cp->run.split), f_.cp->run.unified_memory, false, tqllm::has_mma_m16n8(),
                                               f_.slots, f_.cp->run.small_card);
    auto & ph = tqllm::flashnext::Phases::get(); ph.step(); ph.mark("start");
    auto & checkpoint = *f_.cp;
    auto & run = checkpoint.run;
    const bool resident = f_.slots >= checkpoint.config.experts;
    const bool mk_active = S().mk_guard_.active();
    const bool mk_no_spec = S().mk_no_spec_;
    const int drafts = tqllm::flashnext::agree_split_drafts(
        bool(run.split), run.head_only, S().req_drafts_, f_.drafts, S().live_drafts_, resident,
        [&](int & v) { DecodeModel::split_min(*run.split, &v); }, mk_no_spec);
    const uint64_t step_misses0 = f_.cache ? f_.cache->stats().misses : 0;
    const int y = S().out_.back();
    const bool dfl_loaded = !mk_active && f_.drafter && f_.dfl_feat;
    const bool dfl_on = !mk_no_spec && tqllm::flashnext::request_uses_dflash(dfl_loaded, bool(f_.mtp_cache), S().temp_);
    const bool mtp_on = !mk_no_spec && tqllm::flashnext::request_uses_mtp(dfl_loaded, bool(f_.mtp_cache), S().temp_);
    // head_only: drafting, the head and the MTP layer run on the last rank; it sends the block and the picked tokens
    const bool head = run.head_here();
    int which = 1;
    if (dfl_on && head) {
        const auto choice = tqllm::flashnext::select_drafter_by_residency(dfl_on, bool(f_.mtp_cache), resident);
        which = (choice == tqllm::flashnext::DrafterChoice::Mtp && mtp_on) ? 1 : ((!mtp_on || drafts <= 0) ? 0 : pick_drafter(S().pick_));
    }
    // --split layer, every rank drafting: the pick reads wall-clock rates, which differ per rank; rank 0's choice goes to the
    // others so all run the same step (a rank-local pick made rank 0 verify 32 rows while rank 1 ran 8: "the ranks diverged")
    if (dfl_on && run.split && !run.head_only) DecodeModel::split_agree(*run.split, &which, 1);
    const bool dfl = dfl_on && which == 0;
    if (dfl) f_.drafter->select_sequence(cur_);
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t pos0 = uint32_t(S().model_->position);
    // copy drafts: a continuation of an earlier occurrence of the last 3 tokens (this request or the last few) that starts
    // with the MTP's own first draft replaces the MTP chain (exact either way: the verify keeps what the model emits)
    if (S().ctx_.size() < S().plen_ + S().out_.size()) S().ctx_.insert(S().ctx_.end(), S().out_.begin() + long(S().ctx_.size() - S().plen_), S().out_.end());
    static const bool dfl_tree_cfg = tqllm::env_bool("TQFN_DFL_TREE", true);
    const int dflash_want = dfl && head
        ? std::min(S().req_drafts_ > 0 ? S().req_drafts_ : (drafts > 0 ? drafts : f_.drafter->block() - 1), f_.drafter->block() - 1)
        : 0;
    const bool greedy_head = head && S().temp_ <= 0.f &&
        tqllm::flashnext::split_greedy_head_ok(bool(run.split), run.head_only, run.split ? run.split->world() : 1);
    const bool self_spec_active = run.self_spec && S().model_->loop_on() && drafts > 0;
    const bool use_tree = tqllm::flashnext::should_use_dflash_tree(
        dfl_on, dfl, head, bool(run.split), run.tree, dfl_tree_cfg,
        dflash_use_dcut(f_.slots >= f_.cp->config.experts), dflash_want, self_spec_active);
    // several slots: another request's prompt may have made the banks smaller than this step's rows need (solo_drafts_held).
    // Every rank asks with the same count, so all take part in split_min
    const auto held = [&](int offered) {
        if (slots_.size() < 2 || !run.exact || offered <= 0) return offered;
        int fewest = f_.cache->least_slots();
        if (run.split) DecodeModel::split_min(*run.split, &fewest);
        return tqllm::flashnext::solo_drafts_held(offered, f_.drafts, checkpoint.config.topk, fewest, checkpoint.config.experts);
    };
    static const int copy_min = int(tqllm::env_int("TQFN_COPY_MIN", 6, 0, INT_MAX));
    if (use_tree) {
        static const int tree_budget_cfg = int(tqllm::env_int("TQFN_DFL_TREE_BUDGET", 7, 1, DecodeModel::FullStepGraphs::kMaxN - 1));
        const int tree_budget = std::max(1, held(tqllm::flashnext::dflash_tree_budget(
            tree_budget_cfg, S().req_drafts_, DecodeModel::FullStepGraphs::kMaxN - 1)));
        std::vector<int> tree_toks, tree_par, tree_dep;
        // Softmax sharpness for Gumbel-coupled sampled trees: 0.5 balances depth vs sibling breadth
        // (RTX 3090 Qwen4-35B-A3B-GSQ-RCO-IQ3_S, 6 prompts x 256 tok, T=1.0 top_p=0.95 top_k=20:
        //  0.5 -> 224.1 tok/s, 0.75 -> 219.9 tok/s, 1.0 -> 214.4 tok/s; 6/6 identical text).
        constexpr float kCoupledTreeSharp = 0.5f;
        f_.drafter->set_noise(S().temp_ > 0.f, S().seed_, uint32_t(S().out_.size()), S().temp_,
                              tqllm::flashnext::coupled_draft_log_cut(S().top_k_, S().top_p_));
        f_.drafter->draft_tree(uint32_t(y), pos0, tree_budget, dfl_embed(), dfl_head(), tree_toks, tree_par, tree_dep,
                               S().temp_ > 0.f ? kCoupledTreeSharp : 1.f);
        if (copy_min > 0 && tree_toks.size() >= 2) {
            int match = 0;
            auto cdr = tqllm::flashnext::copy_draft_indexed(S().ctx_, S().ctx_index_, copy_history_, tqllm::flashnext::copy_max_drafts(run.exact), &match);
            if (const int take = tqllm::flashnext::copy_over_tree(match, held(int(cdr.size())), copy_min, run.exact); take > 0 && cdr[0] == tree_toks[1]) {
                cdr.resize(size_t(take));
                tree_toks.resize(1 + cdr.size());
                tree_par.resize(1 + cdr.size());
                tree_dep.resize(1 + cdr.size());
                for (size_t i = 0; i < cdr.size(); ++i) {
                    tree_toks[1 + i] = cdr[i];
                    tree_par[1 + i] = int(i);
                    tree_dep[1 + i] = int(i) + 1;
                }
                ++S().copied_;
            }
        }
        tqllm::spec::SpecBlock<int> block;
        block.tok = tree_toks;
        for (size_t i = 0; i < tree_par.size(); ++i)
            if (tree_par[i] != int(i) - 1) { block.parent = tree_par; break; }
        ph.mark("drafted");
        ph.mark("blocked");
        const bool overlapped = head && (!run.split || run.head_only);
        const float sample_head_t = (!greedy_head && head && !run.split && S().temp_ > 0.f) ? S().temp_ : 0.f;
        const int sample_head_k = S().con_from_ ? 0 : sample_head_topk_budget(sample_head_t, S().top_k_, S().presence_, presence_lastn_cfg(),
                                                          DecodeModel::FullStepGraphs::kSampleTopkMax, loop_break_cfg());
        auto rows = block.chain() ? S().model_->step(tree_toks, nullptr, nullptr, greedy_head, -1, sample_head_t, sample_head_k)
                                  : S().model_->step_tree(tree_toks, tree_par, tree_dep, greedy_head, sample_head_t, sample_head_k);
        ph.mark("trunk");
        std::vector<int> v;
        std::vector<uint8_t> loop_broke;
        if (greedy_head && S().model_->last_step_head_done) {
            ck(cudaStreamSynchronize(cudaStreamPerThread));
            v.resize(tree_toks.size());
            for (size_t i = 0; i < tree_toks.size(); ++i) v[i] = int(S().model_->full_graphs.h_verify_ids[i]);
            constrain_greedy(v, rows->p, tree_toks.data(), block.chain() ? nullptr : tree_par.data());
        } else {
            std::vector<int> chain_drafts;
            if (block.chain()) chain_drafts.assign(tree_toks.begin() + 1, tree_toks.end());
            const bool chain = block.chain();
            v = pick(rows->p, int(tree_toks.size()), tree_toks.data(), int64_t(S().out_.size()), chain ? &chain_drafts : nullptr,
                     chain ? nullptr : tree_par.data(), chain ? nullptr : tree_dep.data(), &loop_broke);
        }
        ph.mark("picked");
        const double step_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const size_t out0 = S().out_.size();
        const auto kept = keep_rows(S(), block, v);
        for (int row : kept.path) if (size_t(row) < loop_broke.size() && loop_broke[size_t(row)]) ++S().loop_breaks_;
        const int m = kept.rows();
        drafter_done(S().pick_, which, m, step_s);
        if (!block.chain()) S().model_->accept_tree(kept.path, tree_toks, overlapped);
        else if (overlapped) S().model_->accept_overlapped(m);
        else S().model_->accept(m);
        count_step(S(), tree_toks.size() - 1, m);
        ph.mark("accepted");
        f_.drafter->inject(f_.dfl_feat->p, m, pos0);
        if (int(S().out_.size()) >= S().generate_ || is_eos(S().out_.back())) S().model_->join_accept();
        trace_step(1, int(tree_toks.size() - 1), {{S().out_.size(), std::vector<int>(S().out_.begin() + long(out0), S().out_.end())}}, {-1});
        ph.mark("catchup");
    } else {
        std::vector<int> dr;
        bool copy_step = false;
        int copy_base = 0;
        float dfl_ms = 0.f;
        bool dfl_used_dcut = false;
        std::vector<float> dfl_confs;
        if (head) {
            if (run.self_spec && S().model_->loop_on() && drafts > 0) {
                const int want = std::min(drafts, DecodeModel::FullStepGraphs::kMaxN - 1);
                const int copy_cap = std::max(want, tqllm::flashnext::kCopyWideMax);
                auto cdr = tqllm::flashnext::copy_draft_indexed(S().ctx_, S().ctx_index_, copy_history_, copy_cap);
                dr = S().model_->self_draft(y, want, 1);
                if (!cdr.empty() && !dr.empty() && cdr[0] == dr[0]) {
                    const int cw = S().allow_wide_copy_ ? tqllm::flashnext::copy_window(int(cdr.size()), want, S().copy_rate_, run.exact)
                                                        : std::min(int(cdr.size()), want);
                    if (cw > int(dr.size())) {
                        dr.assign(cdr.begin(), cdr.begin() + cw);
                        ++S().copied_;
                        copy_step = true;
                    }
                } else {
                    const int win_cap = run.exact ? std::max(want, tqllm::flashnext::kCopyWideMid) : copy_cap;
                    if (S().allow_wide_copy_ && !dr.empty() && int(dr.size()) < win_cap && S().copy_rate_ >= tqllm::flashnext::kCopyWideRate) {
                        const int max_ext = win_cap - int(dr.size());
                        auto ext = max_ext > 0 ? tqllm::flashnext::copy_draft_extended_indexed(S().ctx_, S().ctx_index_, dr, copy_history_, max_ext) : std::vector<int>{};
                        if (!ext.empty()) {
                            const int orig_len = int(dr.size());
                            const int target = tqllm::flashnext::copy_window(orig_len + int(ext.size()), want, S().copy_rate_, run.exact);
                            if (target > orig_len) {
                                dr.insert(dr.end(), ext.begin(), ext.begin() + (target - orig_len));
                                ++S().copied_;
                                copy_step = true;
                                copy_base = orig_len;
                            }
                        }
                    }
                }
            } else {
                static const std::vector<tqllm::flashnext::CopyHistoryEntry> kNoCopyHistory;
                const auto & copy_hist = mk_active ? kNoCopyHistory : copy_history_;
                const int copy_cap = std::max(drafts, tqllm::flashnext::kCopyWideMax);
                dr = f_.mtp_cache && drafts > 0 ? tqllm::flashnext::copy_draft_indexed(S().ctx_, S().ctx_index_, copy_hist, copy_cap) : std::vector<int>{};
                if (f_.mtp_cache && !dr.empty() && dr[0] == S().d1_) {
                    ++S().copied_; copy_step = true;
                    const int cw = S().allow_wide_copy_ ? tqllm::flashnext::copy_window(int(dr.size()), drafts, S().copy_rate_, run.exact)
                                                        : std::min(int(dr.size()), drafts);
                    dr.resize(size_t(cw));
                }
                else if (dfl) {  // one sequence with a DFlash2 drafter (manifest dflash=): its block chain instead of MTP drafts
                    const int dlim = S().req_drafts_ > 0 ? S().req_drafts_ : (drafts > 0 ? drafts : f_.drafter->block() - 1);
                    const int want = tqllm::flashnext::chain_drafts(std::min(dlim, f_.drafter->block() - 1), run.exact);
                    const auto td0 = std::chrono::steady_clock::now();
                    f_.drafter->set_noise(S().temp_ > 0.f, S().seed_, uint32_t(S().out_.size()), S().temp_,
                                          tqllm::flashnext::coupled_draft_log_cut(S().top_k_, S().top_p_));
                    const auto d = f_.drafter->draft(uint32_t(y), pos0, want, dfl_embed(), dfl_head());
                    dfl_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - td0).count();
                    int keep = int(d.size());
                    const auto & confs = f_.drafter->last_confs();
                    if (dflash_use_dcut(f_.slots >= f_.cp->config.experts) && !confs.empty() && confs.size() == d.size()) {
                        dfl_confs = confs;
                        dfl_used_dcut = true;
                        const int r = S().dcut_.select_verify_len(dfl_confs.data(), int(dfl_confs.size()), S().temp_ > 0.f ? 2 : 1);
                        keep = std::max(0, r - 1);
                    }
                    dr.assign(d.begin(), d.begin() + std::min(keep, int(d.size())));
                    if (want > 1 && !dr.empty()) {
                        int match = 0;
                        const auto cdr = tqllm::flashnext::copy_draft_indexed(S().ctx_, S().ctx_index_, copy_hist, tqllm::flashnext::copy_max_drafts(run.exact), &match);
                        if (const int take = tqllm::flashnext::copy_over_chain(match, int(cdr.size()), copy_min, int(dr.size()), run.exact); take > 0 && cdr[0] == dr[0])
                            dr.assign(cdr.begin(), cdr.begin() + take);
                    }
                } else if (f_.mtp_cache && drafts > 0) {
                    draft_noise(uint32_t(S().out_.size()) + 1);  // the chain drafts output indexes size + 1, ... (d1_ is size + 0)
                    dr = S().model_->mtp_drafts(S().d1_, drafts);
                    const int win_cap = run.exact ? std::max(drafts, tqllm::flashnext::kCopyWideMid) : copy_cap;
                    if (S().allow_wide_copy_ && !dr.empty() && int(dr.size()) < win_cap && S().copy_rate_ >= tqllm::flashnext::kCopyWideRate) {
                        const int max_ext = win_cap - int(dr.size());
                        auto ext = max_ext > 0 ? tqllm::flashnext::copy_draft_extended_indexed(S().ctx_, S().ctx_index_, dr, copy_hist, max_ext) : std::vector<int>{};
                        if (!ext.empty()) {
                            const int orig_len = int(dr.size());
                            const int target = tqllm::flashnext::copy_window(orig_len + int(ext.size()), drafts, S().copy_rate_, run.exact);
                            if (target > orig_len) {
                                dr.insert(dr.end(), ext.begin(), ext.begin() + (target - orig_len));
                                ++S().copied_;
                                copy_step = true;
                                copy_base = orig_len;
                            }
                        }
                    }
                }
            }
        }
        ph.mark("drafted");
        if (run.head_only) from_head(run, dr);
        dr.resize(size_t(held(int(dr.size()))));
        ph.mark("blocked");
        const auto tv0 = std::chrono::steady_clock::now();
        tqllm::spec::SpecBlock<int> chain;
        chain.start(y); chain.append(dr.begin(), dr.end());
        const auto & block = chain.tok;
        const float sample_head_t = (!greedy_head && head && !run.split && S().temp_ > 0.f) ? S().temp_ : 0.f;
        const int sample_head_k = S().con_from_ ? 0 : sample_head_topk_budget(sample_head_t, S().top_k_, S().presence_, presence_lastn_cfg(),
                                                          DecodeModel::FullStepGraphs::kSampleTopkMax, loop_break_cfg());
        if (mk_active) {
            require(S().mk_guard_.can_verify_at(pos0),
                    "mongrel_kv_security_error: speculative verify below injected MHSP boundary");
        }
        auto rows = S().model_->step(block, nullptr, nullptr, greedy_head, -1, sample_head_t, sample_head_k);
        ph.mark("trunk");
        std::vector<int> v;
        std::vector<uint8_t> loop_broke;
        if (greedy_head && S().model_->last_step_head_done) {
            ck(cudaStreamSynchronize(cudaStreamPerThread));
            v.resize(block.size());
            for (size_t i = 0; i < block.size(); ++i) v[i] = int(S().model_->full_graphs.h_verify_ids[i]);
            constrain_greedy(v, rows->p, block.data(), nullptr);
        } else {
            v = head ? pick(rows->p, int(block.size()), block.data(), int64_t(S().out_.size()), &dr, nullptr, nullptr, &loop_broke)
                     : std::vector<int>(block.size());
        }
        if (run.head_only) from_head(run, v);
        ph.mark("picked");
        const double step_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const auto kept = keep_rows(S(), chain, v);
        for (int row : kept.path) if (size_t(row) < loop_broke.size() && loop_broke[size_t(row)]) ++S().loop_breaks_;
        const int m = kept.rows();
        if (mk_active && !mk_no_spec) {
            require(tqllm::mhsp_rollback_floor_ok(
                        S().mk_guard_.injected_prefix_end(), S().model_->spec_pos0, m,
                        S().model_->mtp_att.len, S().mk_mtp_floor_),
                    "mongrel_kv_security_error: speculative rollback crossed MHSP boundary");
        }
        if (dfl_on && head) drafter_done(S().pick_, which, m, step_s);
        // one sequence, MTP or DFlash2 catch-up next: the state commit runs beside it
        const bool side_accept = head && (mtp_on || dfl_on) && !run.self_spec && (!run.split || run.head_only);
        if (side_accept) S().model_->accept_overlapped(m); else S().model_->accept(m);
        count_step(S(), dr.size(), m);
        if (copy_step)
            S().copy_rate_ = tqllm::flashnext::copy_rate_after(S().copy_rate_, int(dr.size()) - copy_base, std::max(0, m - 1 - copy_base));
        if (dfl_used_dcut) {
            const float v_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - tv0).count();
            S().dcut_.observe(dfl_ms, int(block.size()), v_ms, dfl_confs.data(), int(dfl_confs.size()), m - 1);
        }
        ph.mark("accepted");
        if (dfl_on && head) f_.drafter->inject(f_.dfl_feat->p, m, pos0);  // the target features of the committed rows (captured by the step)
        trace_step(1, int(dr.size()), {{S().out_.size(), std::vector<int>(v.begin(), v.begin() + m)}}, {-1});
        // no decode-time bank growth: growing every bank at the first decode step rebuilt all 48 banks and cut the hit rate
        // (3090 one card, 32K after short chats: 80 -> 88 % hit, 50.1 -> 80.9 tok/s without; 2x4090 split 8K: 26-36 -> 101)
        const bool done_now = int(S().out_.size()) >= S().generate_ || is_eos(S().out_.back());
        const bool dfl_only = dfl_on && !mtp_on;
        if (head && mtp_on && !dfl_only && !run.self_spec && mtp_after_step(drafts, dfl_loaded)) {
            if (!run.split && !S().model_->gpu_ple_active()) S().model_->ple_queue(S().out_.back());
            const std::vector<int> acc_toks(v.begin(), v.begin() + m);
            draft_noise(uint32_t(S().out_.size()));  // d1_ of the next step: the draft of the next output index
            if (done_now || !S().model_->mtp_batch_async(acc_toks, S().model_->res_keep->p))
                S().d1_ = S().model_->mtp_batch(acc_toks, S().model_->res_keep->p);
            if (mk_active) {
                require(tqllm::mhsp_mtp_offset_invariant_ok(
                            S().mk_guard_.injected_prefix_end(), S().model_->position, S().model_->mtp_att.len, S().mk_mtp_floor_),
                        "mongrel_kv_invalid: MHSP suffix MTP offset invariant violated after decode step");
            }
        }
        if (!S().model_->mtp_pending && (!dfl_on || done_now)) S().model_->join_accept();
        ph.mark("catchup");
    }
    S().last_step_misses_ = f_.cache ? (f_.cache->stats().misses - step_misses0) : 0;
    S().done_ = int(S().out_.size()) >= S().generate_ || is_eos(S().out_.back());
    if (!S().done_ && !run.split && refill_pol.step_drip_bytes && S().last_step_misses_ <= refill_pol.max_prev_misses &&
        f_.cache && !f_.tier && f_.cache->refill_queued())
        f_.cache->drip_refill(refill_pol.step_drip_bytes);
    if (S().done_) ph.report(run.split ? run.split->rank() : 0);
    if (S().done_ && f_.cp->rt.profile_decode_req) { ck(cudaDeviceSynchronize()); ck(cudaProfilerStop()); f_.cp->rt.profile_decode_req = false; }
    if (S().done_) remember_copy(S());
    if (S().done_) report_loop_breaks(S());
    if (S().done_) { S().model_->set_spec(false); ck(cudaDeviceSynchronize());
                 S().last_used_ = ++use_clock_;
                 S().decode_us_ = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - S().t_decode_).count()); }
    if (S().done_ && f_.cold_cache && tqllm::debug_on("mem")) {
        const auto c = f_.cold_cache->stats(); const auto b = S().cold_at_decode_;
        const auto d = f_.cold_store ? f_.cold_store->stats() : ColdExpertStore::Stats{};
        const auto a = S().cold_store_at_decode_;
        std::fprintf(stderr, "COLD_DECODE tokens=%zu steps=%llu hits=%llu misses=%llu h2d_bytes=%llu loads=%llu read_bytes=%llu read_ms=%.3f checksum_ms=%.3f mapped_fault_verify_ms=%.3f\n",
            S().out_.size()-1, (unsigned long long)S().steps_, (unsigned long long)(c.hits-b.hits),
            (unsigned long long)(c.misses-b.misses), (unsigned long long)(c.transfer_bytes-b.transfer_bytes),
            (unsigned long long)(d.loads-a.loads), (unsigned long long)(d.bytes-a.bytes),
            (d.read_ns-a.read_ns)/1e6, (d.checksum_ns-a.checksum_ns)/1e6, (d.mapped_ns-a.mapped_ns)/1e6);
    }
    if (S().done_ && f_.cold_fetch_queue && tqllm::debug_on("mem")) {
        const auto q = f_.cold_fetch_queue->stats(), b = S().cold_fetch_at_decode_;
        std::fprintf(stderr, "COLD_QUEUE prefetched=%llu used=%llu promoted=%llu deduplicated=%llu expired=%llu rejected=%llu demand_reads=%llu completed=%llu\n",
            (unsigned long long)(q.prefetched-b.prefetched), (unsigned long long)(q.used-b.used),
            (unsigned long long)(q.promoted-b.promoted), (unsigned long long)(q.deduplicated-b.deduplicated),
            (unsigned long long)(q.expired-b.expired), (unsigned long long)(q.rejected-b.rejected),
            (unsigned long long)(q.demand_reads-b.demand_reads), (unsigned long long)(q.completed-b.completed));
    }
    if (f_.cache) S().live_drafts_.observe(f_.cache->stats().misses - step_misses0);
    return !S().done_;
} catch (...) {
    if (f_.cp->run.split) f_.cp->run.split->shutdown();
    throw;
}

void FlashNextEngine::spec_step(const int * ids, int n, bool * done) {
    const auto lk = ep_lock();
    const int topk = f_.cp->config.topk;
    std::vector<int> act;
    for (int i = 0; i < n; ++i) {
        auto & sl = slots_[size_t(ids[i])];
        if (!sl.done_ && sl.model_ && sl.model_->mtp_pending && tqllm::flashnext::kv_grow_reply_on()) {
            const size_t ahead = size_t(std::max(0, f_.drafts)) + 1;
            const size_t rem = size_t(std::max(0, sl.generate_ - int(sl.out_.size())));
            const bool need_trunk = tqllm::flashnext::reply_grow_rows(size_t(sl.model_->position), ahead, rem, size_t(sl.model_->kv_capacity), size_t(slot_context())) > 0;
            bool need_mtp_grow = false;
            if (sl.mk_guard_.active() && !sl.mk_no_spec_) {
                const size_t mk_pos = size_t(sl.mk_guard_.injected_prefix_end());
                const size_t mtp_limit = size_t(slot_context()) > mk_pos ? size_t(slot_context()) - mk_pos : 0;
                need_mtp_grow = tqllm::flashnext::reply_grow_rows(size_t(sl.model_->mtp_att.len), ahead, rem, size_t(kv_cap(sl.model_->mtp_att, sl.model_->kv_capacity)), mtp_limit) > 0;
            }
            if (need_trunk || need_mtp_grow) {
                select_slot(ids[i]); sl.d1_ = sl.model_->mtp_batch_end();  // the pending MTP rows land before the K/V moves
            }
        }
        grow_reply(sl);
        done[i] = sl.done_; if (!done[i]) act.push_back(i);
    }
    // fewer drafts per slot when more slots run, so their rows still share one verify pass (each draft row is exact: the
    // text does not depend on the draft count)
    // the fewest slots of any layer (per-layer slot tiers): a step whose routed experts exceed one layer's bank takes the
    // waves path there, which sums the down projection in another order than np 1 (F39; np 8, 11-03: 86 slots in the
    // smallest layer vs 122 on average, 1-2 of 8 answers differed at a near tie)
    int fewest = f_.cache->least_slots();
    // --split layer: the smallest bank over every rank (split_batch_drafts, tests/decode_rules.cpp); each rank alone sees
    // only its own layers and picked its own draft count ("the ranks diverged" at np 8, 11-30)
    std::vector<int> per_rank{fewest};
    if (f_.cp->run.split) { DecodeModel::split_min(*f_.cp->run.split, &fewest); per_rank.push_back(fewest); }
    const bool use_dfl = f_.drafter && !f_.mtp_cache;
    int batch_cap = use_dfl ? (f_.drafter->block() - 1) : f_.drafts;
    bool any_mk_no_spec = false;
    for (int i : act) {
        if (slots_[size_t(ids[i])].mk_no_spec_ || slots_[size_t(ids[i])].mk_guard_.active()) any_mk_no_spec = true;
        else if (slots_[size_t(ids[i])].req_drafts_ > 0) batch_cap = std::min(batch_cap, slots_[size_t(ids[i])].req_drafts_);
    }
    const int drafts = split_batch_drafts(int(act.size()), batch_cap, topk, per_rank, f_.cp->config.experts);
    // a sequence with images has its own RoPE table (M-RoPE): it steps alone
    bool images = false;
    for (int i : act) images = images || (slots_[size_t(ids[i])].model_ && slots_[size_t(ids[i])].model_->rope_mm);
    const bool spec_loaded = bool(f_.mtp_cache) || bool(f_.drafter);
    if (any_mk_no_spec || !tqllm::flashnext::batched_spec_step(int(act.size()), drafts, images, spec_loaded) || f_.cp->run.self_spec) {
        serial_steps_ += act.size() > 1;
        for (int i : act) {
            select_slot(ids[i]);
            done[i] = tqllm::step_alone(S().con_error_, [&] { return spec_advance(); });  // spec_finish throws con_error_
        }
        return;
    }
    ++batched_steps_;
    // every slot drafts and catches up in shared MTP or batched DFlash2 passes
    std::vector<DecodeModel *> ms; std::vector<std::vector<int>> blocks, drs(act.size()); tqllm::spec::SpecBlock<int> chain; std::vector<int> d1s;
    std::vector<uint32_t> pos0s(act.size());
    for (size_t a = 0; a < act.size(); ++a) {
        select_slot(ids[act[a]]); refill_borrowed(/*before_catchup=*/false, /*try_lent=*/a == 0);
        if (S().model_ && S().model_->mtp_pending) S().d1_ = S().model_->mtp_batch_end();
        ms.push_back(S().model_.get()); d1s.push_back(S().d1_);
        pos0s[a] = uint32_t(S().model_->position);
    }
    const auto t_step0 = std::chrono::steady_clock::now();
    const int eff_drafts = use_dfl ? tqllm::flashnext::split_dflash_batch_drafts(int(act.size()), drafts, per_rank, f_.cp->config.experts) : drafts;
    select_slot(ids[act[0]]); bind();
    if (use_dfl) {
        const int want = std::min(eff_drafts, f_.drafter->block() - 1);
        if (want > 0) {
            std::vector<int> dfl_seqs(act.size());
            std::vector<uint32_t> dfl_anchors(act.size());
            for (size_t a = 0; a < act.size(); ++a) {
                dfl_seqs[a] = ids[act[a]];
                dfl_anchors[a] = uint32_t(slots_[size_t(ids[act[a]])].out_.back());
            }
            const auto ds = f_.drafter->draft_multi(dfl_seqs, dfl_anchors, pos0s, want, dfl_embed(), dfl_head());
            for (size_t a = 0; a < act.size(); ++a) drs[a].assign(ds[a].begin(), ds[a].end());
        }
    } else if (f_.mtp_cache) {
        drs = S().model_->mtp_drafts_multi(ms, d1s, eff_drafts);
    }
    const auto t_draft1 = std::chrono::steady_clock::now();
    for (size_t a = 0; a < act.size(); ++a) {
        auto & sl = slots_[size_t(ids[act[a]])];
        if (sl.ctx_.size() < sl.plen_ + sl.out_.size()) sl.ctx_.insert(sl.ctx_.end(), sl.out_.begin() + long(sl.ctx_.size() - sl.plen_), sl.out_.end());
        auto c = eff_drafts > 0 ? tqllm::flashnext::copy_draft_indexed(sl.ctx_, sl.ctx_index_, copy_history_, eff_drafts) : std::vector<int>{};
        if (!c.empty() && !drs[a].empty() && c[0] == drs[a][0] && (!use_dfl || c.size() >= drs[a].size())) {
            drs[a] = std::move(c); ++sl.copied_;
        }
    }
    for (size_t a = 0; a < act.size(); ++a) {
        std::vector<int> block{slots_[size_t(ids[act[a]])].out_.back()}; block.insert(block.end(), drs[a].begin(), drs[a].end());
        blocks.push_back(block);
    }
    select_slot(ids[act[0]]); bind();
    f_.cp->rt.block_seqs = int(act.size());
    bool greedy = true; size_t total = 0;
    for (size_t a = 0; a < act.size(); ++a) { greedy = greedy && slots_[size_t(ids[act[a]])].temp_ <= 0.f; total += blocks[a].size(); }
    const auto rows_d = S().model_->step_multi(ms, blocks, greedy);
    f_.cp->rt.block_seqs = 1;
    const auto t_trunk1 = std::chrono::steady_clock::now();
    std::vector<std::vector<int>> vs(act.size()); std::vector<int> ms_acc(act.size());
    // greedy slots: every slot's verify rows through the head in one launch and one readback (in-graph when FullMultiGraphs ran)
    const std::vector<int> all = !greedy ? std::vector<int>{}
        : ms[0]->last_multi_head_done ? ms[0]->read_multi_verify_ids(int(total))
        : f_.cp->head_argmax_rows(rows_d->p, int(total));
    const auto t_head1 = std::chrono::steady_clock::now();
    size_t off = 0;
    std::vector<std::pair<DecodeModel *, int>> accepts;
    for (size_t a = 0; a < act.size(); ++a) {  // pick each slot; all roll back below, before any MTP catch-up reuses the arena
        select_slot(ids[act[a]]); auto & sl = S();
        std::vector<uint8_t> loop_broke;
        const float * slot_rows = rows_d->p + off * size_t(f_.cp->config.hidden);
        std::vector<int> v;
        try {
            v = greedy ? std::vector<int>(all.begin() + long(off), all.begin() + long(off + blocks[a].size()))
                       : pick(slot_rows, int(blocks[a].size()), blocks[a].data(),
                              -1, &drs[a], nullptr, nullptr, &loop_broke);
            if (greedy) constrain_greedy(v, slot_rows, blocks[a].data(), nullptr);
        } catch (const tqllm::ConstraintError & e) {  // this slot ends here and spec_finish throws; its neighbours go on
            sl.con_error_ = e.what(); v.assign(blocks[a].size(), kEndOfTurn);
        }
        off += blocks[a].size();
        chain.tok = blocks[a];
        const auto kept = keep_rows(sl, chain, v);
        for (int row : kept.path) if (size_t(row) < loop_broke.size() && loop_broke[size_t(row)]) ++sl.loop_breaks_;
        const int m = kept.rows();
        accepts.push_back({sl.model_.get(), m}); count_step(sl, drs[a].size(), m); vs[a] = v; ms_acc[a] = m;
    }
    DecodeModel::accept_multi(accepts, use_dfl);
    const auto t_acc1 = std::chrono::steady_clock::now();
    { std::vector<std::pair<size_t, std::vector<int>>> tr;
      for (size_t a = 0; a < act.size(); ++a) tr.push_back({slots_[size_t(ids[act[a]])].out_.size(), std::vector<int>(vs[a].begin(), vs[a].begin() + ms_acc[a])});
      std::vector<int> sid; for (int i : act) sid.push_back(ids[i]);
      trace_step(int(act.size()), drafts, tr, sid); }
    std::vector<int> d1n(act.size());
    if (use_dfl && f_.dfl_feat) {
        std::vector<int> dfl_seqs(act.size());
        std::vector<const __nv_bfloat16 *> feat_ptrs(act.size());
        size_t feat_off = 0;
        for (size_t a = 0; a < act.size(); ++a) {
            dfl_seqs[a] = ids[act[a]];
            feat_ptrs[a] = f_.dfl_feat->p + feat_off * size_t(f_.drafter->features());
            feat_off += blocks[a].size();
        }
        f_.drafter->inject_multi(dfl_seqs, feat_ptrs, ms_acc, pos0s);
    } else if (f_.mtp_cache) {
        std::vector<std::vector<int>> t(act.size()); std::vector<const float *> hp(act.size());
        for (size_t a = 0; a < act.size(); ++a) { t[a].assign(vs[a].begin(), vs[a].begin() + ms_acc[a]); hp[a] = ms[a]->res_keep->p; }
        select_slot(ids[act[0]]); bind();
        d1n = S().model_->mtp_batch_multi(ms, t, hp);
    }
    if (tqllm::debug_on("phases") && (batched_steps_ == 1 || (batched_steps_ % 10) == 0)) {
        ck(cudaDeviceSynchronize());
        const auto t_end1 = std::chrono::steady_clock::now();
        auto ms_f = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        double tok_sum = 0; for (int m : ms_acc) tok_sum += m;
        std::fprintf(stderr, "BATCH_PHASES step %llu act=%zu drafts=%d tok=%.0f | draft=%.2f trunk=%.2f head=%.2f accept=%.2f inject=%.2f | total=%.2f ms\n",
                     (unsigned long long) batched_steps_, act.size(), eff_drafts, tok_sum,
                     ms_f(t_step0, t_draft1), ms_f(t_draft1, t_trunk1), ms_f(t_trunk1, t_head1),
                     ms_f(t_head1, t_acc1), ms_f(t_acc1, t_end1), ms_f(t_step0, t_end1));
    }
    for (size_t a = 0; a < act.size(); ++a) {
        select_slot(ids[act[a]]); bind(); auto & sl = S();
        sl.d1_ = d1n[a];
        sl.done_ = int(sl.out_.size()) >= sl.generate_ || is_eos(sl.out_.back());
        if (sl.done_ && f_.cp->rt.profile_decode_req) { ck(cudaDeviceSynchronize()); ck(cudaProfilerStop()); f_.cp->rt.profile_decode_req = false; }
        if (sl.done_) remember_copy(sl);
        if (sl.done_) { sl.model_->set_spec(false); ck(cudaDeviceSynchronize());
                        sl.last_used_ = ++use_clock_;
                        sl.decode_us_ = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - sl.t_decode_).count()); }
        done[act[a]] = sl.done_;
    }
}

// The vision encode runs before the request's prefill, outside its plan: with a long conversation kept on the device only
// ~300 MB are free beside the banks (RTX 3090, Qwen4-35B-A3B, 55K tokens kept), and a 4096-token image needs ~1.1 GB.
// The banks lend that room the way grow_kept lends the kept K/V's growth, and come back right after the encode.
int FlashNextEngine::lend_device_memory(size_t bytes) {
    const auto lk = ep_lock();
    if (!f_.cache || f_.expert_banks_tiled_in_place) return 0;  // banks tiled in place at load stay on the card
    if (const auto & split = f_.cp->run.split) {
        if (split->rank() != 0 || vision_mode_error() || vision_model_error()) return 0;
    }
    ck(cudaDeviceSynchronize());
    trim_default_mempool();
    size_t fr = tqllm::device_free_bytes();
    if (fr < bytes && mk_gpu_cache_bytes() > 0u) {
        (void) reclaim_mk_gpu_cache(bytes - fr);
        fr = tqllm::device_free_bytes();
    }
    if (fr < bytes && f_.cp->gpu_embd_bytes() > 0) {
        (void) release_gpu_embd_if_loaded("image encode room");
        fr = tqllm::device_free_bytes();
    }
    if (fr >= bytes) return 0;
    const size_t held = f_.cache->stats().device_bytes;
    const int n = banks().lend(bytes);
    const size_t lent = held - f_.cache->stats().device_bytes;
    std::fprintf(stderr, "tqllm: image encode needs %zu MB, %zu MB free: lent %d expert banks (%zu MB), %zu MB free\n", bytes >> 20, fr >> 20, n,
                 lent >> 20, tqllm::device_free_bytes() >> 20);
    return n;
}

tqllm::BankOwner & FlashNextEngine::banks() {
    if (!banks_) {
        auto ops = tqllm::bank_owner_ops(*f_.cache);
        ops.loan.free_bytes = [] { return tqllm::device_free_bytes(); };
        // as the prefill's refill: the bank is rebuilt at the slots the free memory gives it now, loaded with as many of its
        // held experts as the unified refill policy says (prepare refuses more experts than the bank has slots); vision
        // loans affect only the serving rank, so refill each bank locally with split=false
        ops.loan.refill = [this](int l, const std::vector<int> & top) {
            return refill_layer_bank(l, top, 0, false, false) ? tqllm::BankReturn::Loaded : tqllm::BankReturn::Later;
        };
        ops.loan.rollback = nullptr;  // refill_layer_bank rolls back itself (the prefill's refill calls it too)
        ops.stale = [this] { ++f_.cp->rt.bank_epoch; };
        banks_ = std::make_unique<tqllm::BankOwner>(std::move(ops));
    }
    return *banks_;
}

bool FlashNextEngine::refill_layer_bank(int l, const std::vector<int> & routed, size_t tail_count, bool split,
                                        bool full_res_needs_model_slots, bool log_slow) {
    if (routed.empty()) return false;
    try {
        const int cap = f_.cache->plan_slots(l);
        const tqllm::LayerBankBytes cost = f_.cache->layer_bank_bytes(l);
        const size_t spare = tqllm::flashnext::lent_refill_keep_bytes(
            f_.cp->run.small_card, slots_.size(), f_.slots, f_.cp->config.experts, bool(f_.drafter));
        if (cost.banked() ? !tqllm::can_refill_lent_bytes(tqllm::device_free_bytes(), cost.at(cap), spare) : cap <= 0) {
            f_.cache->unplan_slots(l);
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        struct Say { bool on; int l, cap; std::chrono::steady_clock::time_point t0;
            ~Say() { const double b = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                     if (on && b > 20) std::fprintf(stderr, "tqllm: refill layer %d: %d slots, plan 0 ms, build %.0f ms\n", l, cap, b); } } say{log_slow, l, cap, t0};
        const bool full_res = full_res_needs_model_slots
            ? (tqllm::flashnext::preload_all_experts(cap, f_.cache->experts()) && f_.slots >= f_.cp->config.experts)
            : (cap >= f_.cache->experts());
        const auto pol = tqllm::flashnext::select_refill_policy(
            split, f_.cp->run.unified_memory, full_res, tqllm::has_mma_m16n8(), cap, f_.cp->run.small_card);
        const std::vector<int> top = f_.cache->fit_subset(l, routed);
        const auto ld = tqllm::flashnext::plan_refill(std::min(top.size(), size_t(cap)), tail_count, pol);
        size_t seed_n = ld.now;
        if (f_.tier && f_.tier->has_layer(l)) {
            const int act = f_.tier->class_active_blocks(l);
            if (act > 0 && seed_n > size_t(act)) seed_n = size_t(act);
        }
        f_.cache->prepare(l, std::vector<int>(top.begin(), top.begin() + ptrdiff_t(seed_n)));
        if (!f_.tier && ld.later) {
            f_.cache->queue_refill(l, std::vector<int>(top.begin() + ptrdiff_t(seed_n),
                                                       top.begin() + ptrdiff_t(ld.now + ld.later)));
        }
        return f_.cache->bank_ready(l);
    } catch (...) {
        f_.cache->rollback_refill(l);
        throw;
    }
}

const char * FlashNextEngine::vision_mode_error() const {
    const auto & run = f_.cp->run;
    if (run.experts) return "image input does not support --split experts";
    if (run.split && (run.split->world() != 2 || slots_.size() != 1))
        return "image input with --split layer requires two ranks and --np 1";
    return nullptr;
}

const char * FlashNextEngine::vision_model_error() const {
    const auto & cp = *f_.cp;
    if (cp.msec[0] <= 0 || cp.msec[1] <= 0 || cp.msec[2] <= 0)
        return "this model file has no M-RoPE sections (rope.dimension_sections): no image input";
    if (f_.drafter) return "image input does not run with a DFlash2 drafter (manifest dflash=)";
    return nullptr;
}

void FlashNextEngine::return_device_memory() noexcept {
    size_t refilled = 0, n = 0;
    try {
        const auto lk = ep_lock();
        if (!banks_lent()) return;
        using pclk = std::chrono::steady_clock; const auto t0 = pclk::now();
        n = banks().lent().size();
        (void) cudaDeviceSynchronize();
        try { trim_default_mempool(); } catch (...) { (void) cudaGetLastError(); }
        const auto back = banks().give_back();
        refilled = size_t(back.loaded);
        if (back.failed >= 0)
            std::fprintf(stderr, "tqllm: lent bank refill deferred on layer %d (%s); %zu remaining\n", back.failed, back.error.c_str(), banks().lent().size());
        if (!refilled) return;
        f_.cache->wait_misses();
        ck(cudaDeviceSynchronize());
        std::fprintf(stderr, "tqllm: refilled %zu of %zu lent expert banks in %.0f ms\n", refilled, n,
                     std::chrono::duration<double, std::milli>(pclk::now() - t0).count());
    } catch (const std::exception & e) {
        (void) cudaGetLastError();
        (void) cudaDeviceSynchronize();
        if (refilled) {
            std::fprintf(stderr, "tqllm: %zu of %zu lent expert banks refilled (%s); remaining banks refill on demand\n",
                         refilled, n, e.what());
        }
    } catch (...) {
        (void) cudaGetLastError();
        (void) cudaDeviceSynchronize();
    }
}

void FlashNextEngine::ledger(const char * at) const {
    size_t fr = 0, tot = 0; ck(cudaMemGetInfo(&fr, &tot));
    cudaMemPool_t pool; uint64_t res = 0, used = 0; ck(cudaDeviceGetDefaultMemPool(&pool, 0));
    ck(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &res)); ck(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used));
    const double M = 1048576.0, trunk = f_.cache->stats().device_bytes / M, mtp = (f_.mtp_cache ? f_.mtp_cache->stats().device_bytes : 0) / M,
                 stage = 2.0 * DecodeModel::stage().half_bytes / M, arena = f_.arena.size / M, gdn = tqllm_cuda::fn_gdn_workspace_bytes() / M,
                 inuse = (tot - fr) / M, other = inuse - res / M - trunk - mtp - stage - arena - gdn;
    size_t kv = 0; for (const auto & sl : slots_) if (sl.model_) kv += sl.model_->kv_device_bytes();
    // other, split: the slots' attention K/V on the device, and every tracked device allocation (K/V pages included)
    std::fprintf(stderr, "LEDGER %s: in use %.0f = pool %.0f (used %.0f) + trunk banks %.0f + MTP banks %.0f + staging %.0f + arena %.0f + "
                 "GDN ws %.0f + other %.0f (K/V %.0f, tracked %.0f) | free %.0f\n", at, inuse, res / M, used / M, trunk, mtp, stage, arena,
                 gdn, other, kv / M, tqllm_cuda::dev_bytes_counter().load() / M, fr / M);
    if (std::strncmp(at, "request start", 13) == 0) {  // the largest tracked allocations: what a request start still holds
        std::vector<size_t> sz; { std::lock_guard<std::mutex> lock(tqllm_cuda::dev_mutex()); for (const auto & e : tqllm_cuda::dev_sizes()) sz.push_back(e.second); }
        std::sort(sz.rbegin(), sz.rend()); std::string top;
        for (size_t i = 0; i < std::min<size_t>(sz.size(), 12); ++i) top += " " + std::to_string(sz[i] >> 20);
        std::fprintf(stderr, "LEDGER tracked: %zu allocations, largest (MB):%s\n", sz.size(), top.c_str());
        // the prompt cache's kept states (pool memory, not in the tracked list): snapshot, idle-prefill (alt), grid, block
        for (size_t i = 0; i < slots_.size(); ++i) {
            const auto & s = slots_[i];
            const auto kb = [M](const auto & a, const auto & b, const auto & c) {
                return (SlotState::kept_bytes(a) + SlotState::kept_bytes(b) + SlotState::kept_bytes(c)) / M; };
            const double snap = kb(s.snap_state_, s.snap_conv_, s.snap_ple_), alt = kb(s.alt_state_, s.alt_conv_, s.alt_ple_),
                         grid = kb(s.grid_state_, s.grid_conv_, s.grid_ple_), block = kb(s.block_state_, s.block_conv_, s.block_ple_);
            if (snap + alt + grid + block > 0)
                std::fprintf(stderr, "LEDGER kept states, slot %zu: snapshot %.0f MB (at %d), alt %.0f, grid %.0f (at %d), block %.0f (at %d)\n",
                             i, snap, s.snap_, alt, grid, s.grid_snap_, block, s.block_snap_);
        }
    }
}

void FlashNextEngine::drain_idle() {
    const auto lk = ep_lock();
    if (banks_lent()) return_device_memory();
    if (f_.cp->run.split) return;
    if (f_.tier) { (void) attach_idle_tier(1); return; }
    if (!f_.cache || !f_.cache->refill_queued()) return;
    const auto pol = select_refill_policy(false, f_.cp->run.unified_memory, false, tqllm::has_mma_m16n8(),
                                          f_.slots, f_.cp->run.small_card);
    if (!pol.drain_on_done) return;
    while (f_.cache->drip_refill(SIZE_MAX / 4) == 0 && f_.cache->refill_queued()) {}
}

bool FlashNextEngine::prefill_ahead(int s, const std::vector<uint32_t> & prefix) {
    if (!turns() || slots_.size() != 1 || s != 0 || f_.cp->run.split || f_.cp->run.experts) return false;
    const auto lk = ep_lock();
    auto & sl = slots_[0];
    if (!sl.model_ || sl.serving_ || !sl.done_ || sl.snap_ <= 0 || !sl.imgs_.empty() || sl.mk_guard_.active()) return false;
    if (!tqllm::flashnext::allow_idle_prefill(tqllm::device_free_bytes())) return false;
    std::vector<uint32_t> p = prefix; p.push_back(f_.cp->run.im_start);  // the next message's start: the state is kept there
    const int P0 = reusable_prefix(sl.seq_, sl.snap_, p);
    if (!P0 || int(p.size()) < P0 + 3 || p.size() + 1 + 16 > slot_context()) return false;
    cur_ = 0;
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<int> old_seq = sl.seq_; const int old_snap = sl.snap_;
    auto hook = std::move(first_token_hook_); first_token_hook_ = nullptr;
    sl.stash_ = true;
    try { spec_begin(p, 1, 0); }
    catch (const std::exception & e) {
        std::fprintf(stderr, "tqllm: idle prefill of the returned answer failed: %s\n", e.what());  // spec_begin cleaned up (abort_prefill)
        sl.stash_ = false; sl.done_ = true; sl.serving_ = false; sl.model_.reset(); sl.snap_ = sl.live_ = 0; sl.drop_alt(); sl.drop_grid(); sl.drop_block();
        first_token_hook_ = std::move(hook); ep_note_state(); return false;
    }
    first_token_hook_ = std::move(hook);
    S().done_ = true; S().serving_ = false; S().last_used_ = ++use_clock_; ep_note_state();
    if (sl.stash_ || sl.alt_state_.empty()) { sl.stash_ = false; sl.drop_alt(); }  // no new snapshot was taken
    else { sl.alt_seq_ = old_seq; sl.alt_snap_ = old_snap; }
    std::fprintf(stderr, "tqllm: prefilled the returned answer while idle: %zu tokens in %.2f s (kept at %d)\n", p.size() - size_t(P0),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), sl.snap_);
    return true;
}

}  // namespace tqllm::flashnext
