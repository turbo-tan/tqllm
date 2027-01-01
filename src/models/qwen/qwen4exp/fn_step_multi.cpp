// Flash-Next multi-sequence batched step and static CUDA graph cache.
#include "fn_model.hpp"
#include "core/graph_lifetime_hooks.hpp"
#include "core/pinned_host_cuda.hpp"
#include "debug.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <tuple>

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
        if (!h_in) ck(tqllm::pin_host(reinterpret_cast<void **>(&h_in), size_t(kInInts) * sizeof(int)));
    }
    void clear() {
        if (!execs.empty()) cudaDeviceSynchronize();
        for (auto & [k, exec] : execs) {
            if (exec) tqllm::graph_exec_destroy(exec);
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
            if (it->second && it->second != exec) (void) tqllm::graph_exec_destroy(it->second);
            it->second = exec;
            touch_lru(key);
            return;
        }
        if (cap > 0) {
            while (execs.size() >= cap && !lru.empty()) {
                const FullMultiKey victim = lru.front();
                lru.erase(lru.begin());
                if (auto vit = execs.find(victim); vit != execs.end()) {
                    if (vit->second) (void) tqllm::graph_exec_destroy(vit->second);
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
                if (it->second) tqllm::graph_exec_destroy(it->second);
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
    const bool use_gpu_ple = cp.run.owns_ple(c) && cp.gpu_ple() != nullptr;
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
    const bool use_gpu_embd = (cp.gpu_embd() != nullptr);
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
        gm.kv_epoch = UINT64_MAX;
    }
    if (gm.kv_epoch != cp.rt.kv_epoch) {
        // Re-warm eagerly (!d_pos) after kv_epoch changes so gather caches reset before capture.
        gm.clear();
        gm.kv_epoch = cp.rt.kv_epoch;
        multi_warmed[std::make_pair(&cp, cp.rt.bank_epoch)] = 0;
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
                    if (a.k && a.v && a.len == m.position)
                        kv_decode_tail_to_device(a, k_rb, v_rb, m.position, tail_end, &cp.rt.kv_epoch);
                    if (gm.kv_epoch != cp.rt.kv_epoch || !a.k || !a.v || !a.k->range_on_device(k_rb, m.position, tail_end) ||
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
                    tqllm::graph_exec_destroy(e);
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
                if (!use_gpu_embd && !gm.h_de) ck(tqllm::pin_host(reinterpret_cast<void **>(&gm.h_de), size_t(FullMultiGraphs::kMaxN) * size_t(h) * sizeof(float)));
                if (greedy_head) {
                    if (!gm.head_in || gm.head_in->count < size_t(FullMultiGraphs::kMaxN) * h) gm.head_in = std::make_unique<Device<__half>>(size_t(FullMultiGraphs::kMaxN) * h);
                    if (!gm.d_verify_ids) gm.d_verify_ids = std::make_unique<Device<uint32_t>>(FullMultiGraphs::kMaxN);
                    if (!gm.h_verify_ids) ck(tqllm::pin_host(reinterpret_cast<void **>(&gm.h_verify_ids), size_t(FullMultiGraphs::kMaxN) * sizeof(uint32_t)));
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
                    tqllm_cuda::fn_gather_embd_rows_f32(cp.gpu_embd_type(), cp.gpu_embd(), gm.d_toks_ptr(), gm.de->p, h, n, cp.gpu_embd_vocab(), nullptr);
                tqllm_cuda::hc_init(gm.de->p, residual->p, h, c.hc, n, nullptr);
                const float * dp_ptr = nullptr;
                if (use_gpu_ple) {
                    for (size_t i = 0; i < segs.size(); ++i)
                        tqllm_cuda::fn_gather_ple(cp.gpu_ple_type(), cp.gpu_ple(), gm.d_ple_meta_ptr(int(i)),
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
                ck(tqllm::graph_exec_instantiate(&exec, cg, 0));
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
                if (exec) { tqllm::graph_exec_destroy(exec); exec = nullptr; }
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
                    ck(tqllm::graph_exec_destroy(exec));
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
        tqllm_cuda::fn_gather_embd_rows_f32(cp.gpu_embd_type(), cp.gpu_embd(), ensure_toks(), de->p, h, n, cp.gpu_embd_vocab(), nullptr);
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
            tqllm_cuda::fn_gather_ple(cp.gpu_ple_type(), cp.gpu_ple(), d_meta.p + i * size_t(tqllm_cuda::kPleMetaInts),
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
