// Flash-Next MTP drafting: the MTP layer on prompt rows (catch-up) and drafts from its own output.
#include <cstring>
#include "fn_model.hpp"
#include "core/device_caps.hpp"
#include "decode_rules.hpp"

namespace {
std::vector<float> gather_token_embd(const Checkpoint & cp, const int * tokens, int n) {
    std::vector<uint64_t> rows(tokens, tokens + n);
    return cp.file("token_embd.weight").gather_rows("token_embd.weight", rows);
}

void project_mtp_eh(const Checkpoint & cp, const std::string & nx,
                    const float * en, const float * hn, float * residual,
                    int n, float * cat_buf = nullptr) {
    const int h = cp.config.hidden, hc = cp.config.hc;
    if (cp.mtp_split_eh) {
        Device<float> e_out(size_t(n) * h);
        cp.project(nx + "eh_proj_embd.weight", en, e_out.p, h, h, n);
        cp.project(nx + "eh_proj_hidden.weight", hn, residual, h, h, n * hc);
        tqllm_cuda::fn_add_broadcast_f32(e_out.p, residual, h, hc, n, nullptr);
        return;
    }
    std::unique_ptr<Device<float>> owned_cat;
    float * cat = cat_buf;
    if (!cat) {
        owned_cat = std::make_unique<Device<float>>(size_t(n) * hc * 2 * h);
        cat = owned_cat->p;
    }
    for (int sidx = 0; sidx < hc; ++sidx)
        ck(cudaMemcpy2DAsync(cat + size_t(sidx) * 2 * h, size_t(hc) * 2 * h * sizeof(float), en, size_t(h) * sizeof(float),
                             size_t(h) * sizeof(float), size_t(n), cudaMemcpyDeviceToDevice, nullptr));
    ck(cudaMemcpy2DAsync(cat + h, size_t(2) * h * sizeof(float), hn, size_t(h) * sizeof(float), size_t(h) * sizeof(float),
                         size_t(n) * hc, cudaMemcpyDeviceToDevice, nullptr));
    cp.project(nx + "eh_proj.weight", cat, residual, 2 * h, h, n * hc);
}

template <class Upload>
void mtp_project_eh_input(const Checkpoint & cp, const std::string & nx, const int * tokens, int n,
                          const float * h_rows, float * residual, bool allow_fuse, Upload && upload_de) {
    const int h = cp.config.hidden, hc = cp.config.hc;
    if (!cp.mtp_split_eh && allow_fuse && cp.gpu_embd_q5k() && h <= 4096 && (h % 256) == 0) {
        Device<float> cat(size_t(n) * hc * 2 * h);
        Device<int> dtok(n);
        ck(cudaMemcpy(dtok.p, tokens, size_t(n) * sizeof(int), cudaMemcpyHostToDevice));
        if (tqllm_cuda::fn_mtp_embed_hnorm_cat(cp.gpu_embd_q5k(), dtok.p, h_rows,
                                               cp.dense_device(nx + "enorm.weight"), cp.dense_device(nx + "hnorm.weight"),
                                               cat.p, h, hc, n, cp.gpu_embd_vocab(), float(cp.epsilon), nullptr)) {
            cp.project(nx + "eh_proj.weight", cat.p, residual, 2 * h, h, n * hc);
            return;
        }
    }
    Device<float> de(size_t(n) * h), en(size_t(n) * h), hn(size_t(n) * hc * h);
    upload_de(de);
    tqllm_cuda::hc_norm(de.p, cp.dense_device(nx + "enorm.weight"), en.p, h, 1, n, float(cp.epsilon), nullptr);
    tqllm_cuda::hc_norm(h_rows, cp.dense_device(nx + "hnorm.weight"), hn.p, h, hc, n, float(cp.epsilon), nullptr);
    project_mtp_eh(cp, nx, en.p, hn.p, residual, n);
}

void upload_mtp_graph_inputs(const Checkpoint & cp, DecodeModel::MtpGraphs & g,
                             const std::vector<int> & tokens, const float * h_rows, int pos) {
    const int n = int(tokens.size()), h = cp.config.hidden, width = h * cp.config.hc;
    require(n > 0 && n <= DecodeModel::MtpGraphs::kMaxN, "MTP graph input count out of range");
    *g.h_pos = pos;
    if (cp.gpu_embd_q5k()) {
        std::copy(tokens.begin(), tokens.end(), g.h_toks);
        ck(cudaMemcpyAsync(g.d_toks->p, g.h_toks, size_t(n) * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    } else {
        const auto embedding = gather_token_embd(cp, tokens.data(), n);
        require(embedding.size() == size_t(n) * size_t(h), "MTP graph embedding size differs");
        std::memcpy(g.h_de, embedding.data(), embedding.size() * sizeof(float));
        ck(cudaMemcpyAsync(g.d_de->p, g.h_de, embedding.size() * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
    }
    ck(cudaMemcpyAsync(g.d_pos->p, g.h_pos, sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    ck(cudaMemcpyAsync(g.d_hin->p, h_rows, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
}
}  // namespace

namespace {
// the coupled pick's parameter block and scratch, zeroed (on = 0: argmax drafts) before any graph that reads them is captured
void ensure_draft_noise(DecodeModel::MtpGraphs & g) {
    if (g.d_noise) return;
    static_assert(sizeof(tqllm_cuda::FnDraftNoise) == 6 * sizeof(uint32_t), "FnDraftNoise layout");
    g.d_noise = std::make_unique<Device<uint32_t>>(6);
    g.d_noise_scratch = std::make_unique<Device<float>>(size_t(tqllm_cuda::kFnCoupledPickScratch));
    ck(cudaHostAlloc(&g.h_noise, DecodeModel::MtpGraphs::kNoiseRing * sizeof(tqllm_cuda::FnDraftNoise), cudaHostAllocDefault));
    g.noise_now = tqllm_cuda::FnDraftNoise{0, 0, 0, 1.f, 0.f};
    g.h_noise[0] = g.noise_now;
    ck(cudaMemcpy(g.d_noise->p, g.h_noise, sizeof(tqllm_cuda::FnDraftNoise), cudaMemcpyHostToDevice));
}
}  // namespace

void DecodeModel::set_draft_noise(bool on, uint64_t seed, uint32_t pos, float temp, float log_cut) {
    auto & g = mtp_graphs;
    if (!g.d_noise || (!on && !g.noise_now.on)) return;  // no captured draft head yet, or argmax drafts already set
    g.noise_now = tqllm_cuda::FnDraftNoise{seed, pos, on ? 1u : 0u, on && temp > 0.f ? 1.f / temp : 1.f, log_cut};
    g.noise_at = (g.noise_at + 1) % MtpGraphs::kNoiseRing;
    g.h_noise[g.noise_at] = g.noise_now;
    ck(cudaMemcpyAsync(g.d_noise->p, g.h_noise + g.noise_at, sizeof(tqllm_cuda::FnDraftNoise), cudaMemcpyHostToDevice, cudaStreamPerThread));
}

int DecodeModel::mtp_batch(const std::vector<int> & tokens, const float * h_rows, int first_prompt_token) {
    require(mtp_experts, "MTP not loaded (--mtp)");
    const int n = int(tokens.size()), L = c.layers;
    const std::string nx = "blk." + std::to_string(L) + ".nextn.";
    if (const int r = mtp_batch_graph(tokens, h_rows, first_prompt_token); r >= 0) return r;
    auto residual = std::make_unique<Device<float>>(size_t(n) * width);
    mtp_project_eh_input(cp, nx, tokens.data(), n, h_rows, residual->p, first_prompt_token < 0, [&](Device<float> & de) {
        auto embedding = gather_token_embd(cp, tokens.data(), n);
        if (first_prompt_token >= 0)
            tqllm::flashnext::replace_image_embedding_rows(embedding, img_rows, img_emb, size_t(h), first_prompt_token);
        de.put(embedding);
    });
    layer_forward(L, residual, n, nullptr, &mtp_att, *mtp_experts);
    ck(cudaMemcpyAsync(mtp_h->p, residual->p + size_t(n - 1) * width, size_t(width) * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
    Device<float> norm{size_t(width)}, out{size_t(h)};
    tqllm_cuda::hc_norm(residual->p + size_t(n - 1) * width, cp.dense_device(nx + "hc_head_norm.weight"), norm.p, h, c.hc, 1, float(cp.epsilon), nullptr);
    mix_device(cp, nx + "hc_head_", norm.p, 1, out.p, nullptr);
    const bool conf_on = cp.run.draft_tau > 0.f;
    return cp.draft_head_argmax_device(out.p, 1, conf_on ? &draft_conf : nullptr);
}

// mtp_batch as one static graph per (rows, position bucket, sparse): the token ids and the position go in through pinned
// buffers, the embedding rows are gathered on the device, and one readback brings the draft and its peak. -1: not taken
// (the eager path runs). Each key's first call runs eager so lazy device tables are built outside a capture.
int DecodeModel::mtp_batch_graph(const std::vector<int> & tokens, const float * h_rows, int first_prompt_token) {
    if (tqllm::flashnext::eager_graph_debug()) return -1;
    using G = MtpGraphs;
    const int n = int(tokens.size()), L = c.layers;
    const bool embd_ready = cp.gpu_embd_q5k() != nullptr || cp.mtp_split_eh;
    auto & g = mtp_graphs;
    const bool sparse = mtp_att.len + n > std::max(2048, cp.run.qsa_from);
    const int mtp_cap = kv_cap(mtp_att, kv_capacity);
    const int pos_bucket = tqllm::flashnext::decode_pos_bucket(mtp_att.len + n, kv_capacity, sparse);
    const int tail_end = tqllm::flashnext::kv_step_rows_end(mtp_att.len, n, mtp_cap);  // the rows this call writes (fn_step)
    const size_t k_rb = mtp_att.k ? mtp_att.k->bytes / size_t(mtp_cap) : 0;
    const size_t v_rb = mtp_att.v ? mtp_att.v->bytes / size_t(mtp_cap) : 0;
    if (mtp_att.k && mtp_att.v) kv_decode_tail_to_device(mtp_att, k_rb, v_rb, mtp_att.len, tail_end);
    const bool kv_dev = mtp_att.k && mtp_att.v && mtp_att.k->range_on_device(k_rb, mtp_att.len, tail_end) &&
                        mtp_att.v->range_on_device(v_rb, mtp_att.len, tail_end);
    auto eager = [&](const char * why) {  // TQLLM_DEBUG=graphs: why an MTP step ran eager (once per reason)
        static std::set<std::string> said;
        if (tqllm::debug_on("graphs") && said.insert(why).second) std::fprintf(stderr, "tqllm: MTP step eager: %s\n", why);
        return -1;
    };
    if (spec && first_prompt_token < 0 && !kv_dev) return eager("MTP K/V tail on the host");
    const bool split_blocks_mtp = tqllm::flashnext::split_blocks_mtp_graph(bool(cp.run.split), cp.run.head_only, cp.run.last_rank);
    if (!spec || !tqllm::flashnext::mtp_graph_ok(n, G::kMaxN, first_prompt_token >= 0, g_arena && !g_persistent, cp.rt.hot_map != nullptr,
                                                 split_blocks_mtp, embd_ready, kv_dev, mtp_att.len,
                                                 mtp_cap, g.fail))
        return spec && first_prompt_token < 0 && n <= G::kMaxN ? eager(g.fail ? "an earlier capture failed" : "no arena, hot/cold, --split, no device embedding table or no K/V room") : -1;
    const int sparse_from = std::max(2048, cp.run.qsa_from);
    std::vector<int> slot_tmp;
    if (!mtp_experts->full_bank(L, slot_tmp) || !tqllm::flashnext::device_maps(n, c.topk, mtp_experts->slots(L), c.experts, spec))
        return eager(("MTP experts not all resident (bank " + std::string(mtp_experts->bank_ready(L) ? "partial" : "missing") + ", " +
                      std::to_string(mtp_experts->slots(L)) + " slots)").c_str());
    if (sparse && mtp_att.qsa && !tqllm_cuda::qsa_tc_ok(cp.attention_heads, cp.attention_kvheads, cp.attention_dim)) return eager("no QSA tensor-core path");
    const void * ak = mtp_att.k->p, * av = mtp_att.v->p;
    const void * dk = mtp_att.dense_k ? mtp_att.dense_k->p : nullptr, * dv = mtp_att.dense_v ? mtp_att.dense_v->p : nullptr;
    const void * qr = mtp_att.qsa ? mtp_att.qsa->keys().raw() : nullptr;
    if (g.epoch != cp.rt.bank_epoch || g.kv_epoch != cp.rt.kv_epoch || g.arena_base != g_arena->base || g.cap != kv_capacity || g.att_k != ak || g.att_v != av ||
        g.dense_k != dk || g.dense_v != dv || g.qsa_raw != qr) {
        g.clear();
        g.epoch = cp.rt.bank_epoch; g.kv_epoch = cp.rt.kv_epoch; g.arena_base = g_arena->base; g.cap = kv_capacity;
        g.att_k = ak; g.att_v = av; g.dense_k = dk; g.dense_v = dv; g.qsa_raw = qr;
    }
    if (mtp_att.k->any_host() || mtp_att.v->any_host()) make_host_gather(cp, L);
    const std::tuple<int, int, int> key{n, pos_bucket, sparse ? 1 : 0};
    auto it = g.execs.find(key);
    if (it == g.execs.end() && g.seen.insert(key).second) return -1;
    if (mtp_att.qsa && mtp_att.qsa->size() > mtp_att.len) mtp_att.qsa->truncate(mtp_att.len);
    const int saved_len = mtp_att.len, saved_qsa = mtp_att.qsa ? mtp_att.qsa->size() : 0;
    const size_t arena_used = g_arena->used, mallocs0 = g_capture_mallocs;
    cudaGraph_t cg = nullptr;
    cudaGraphExec_t exec = nullptr;
    try {
    if (it == g.execs.end()) {
        PersistentAlloc keep;
        constexpr int MN = G::kMaxN;
        if (!g.d_toks) g.d_toks = std::make_unique<Device<int>>(MN);
        if (!g.d_pos) g.d_pos = std::make_unique<Device<int>>(1);
        if (!g.d_hin) g.d_hin = std::make_unique<Device<float>>(size_t(MN) * width);
        if (h > 4096 || (h % 256) || cp.mtp_split_eh) {
            if (!g.d_de) g.d_de = std::make_unique<Device<float>>(size_t(MN) * h);
            if (!g.d_en) g.d_en = std::make_unique<Device<float>>(size_t(MN) * h);
            if (!g.d_hn) g.d_hn = std::make_unique<Device<float>>(size_t(MN) * width);
        }
        if (!cp.mtp_split_eh && !g.d_cat) g.d_cat = std::make_unique<Device<float>>(size_t(MN) * c.hc * 2 * h);
        if (!g.d_res) g.d_res = std::make_unique<Device<float>>(size_t(MN) * width);
        if (!g.pp) g.pp = std::make_unique<Device<float>>(size_t(MN) * width);
        if (!g.d_norm) g.d_norm = std::make_unique<Device<float>>(size_t(width));
        if (!g.d_out) g.d_out = std::make_unique<Device<float>>(size_t(h));
        if (!g.d_head_in) g.d_head_in = std::make_unique<Device<__half>>(size_t(h));
        if (cp.draft_vocab()) { (void) cp.draft_head_resident(); (void) cp.draft_vocab_device(); }
        else (void) cp.head_resident();
        if (!g.d_logits || g.d_logits->count < size_t(cp.draft_head_rows())) g.d_logits = std::make_unique<Device<float>>(size_t(cp.draft_head_rows()));
        if (!g.d_pack) g.d_pack = std::make_unique<Device<uint32_t>>(2 + tqllm_cuda::kFnSoftmaxPeakScratch);
        ensure_draft_noise(g);
        if (!g.h_toks) ck(cudaHostAlloc(&g.h_toks, size_t(MN) * sizeof(int), cudaHostAllocDefault));
        if (!g.h_pos) ck(cudaHostAlloc(&g.h_pos, sizeof(int), cudaHostAllocDefault));
        if (!g.h_pack) ck(cudaHostAlloc(&g.h_pack, 2 * sizeof(uint32_t), cudaHostAllocDefault));
        if (!cp.gpu_embd_q5k() && !g.h_de) ck(cudaHostAlloc(&g.h_de, size_t(MN) * size_t(h) * sizeof(float), cudaHostAllocDefault));
        if (mtp_att.qsa) {
            mtp_att.qsa->reserve_dpos(MN, cudaStreamPerThread);
            mtp_att.qsa->prepare_rope(tqllm::flashnext::graph_prepare_rope_last(mtp_att.len, n, kv_capacity), cudaStreamPerThread);
        }
        if (sparse && (!g.qsa_batch || g.qsa_batch->max_blocks < (kv_capacity + 3) / 4 || !g.qsa_batch->lean)) {
            g.qsa_batch.reset();
            g.qsa_batch = std::make_unique<tqllm_cuda::QsaBatchScratch>(MN, kv_capacity, 4, 2048);
            if (!g.qsa_batch->lean) { g.fail = true; return eager("QSA batch scratch not lean"); }
        }
    }
    upload_mtp_graph_inputs(cp, g, tokens, h_rows, mtp_att.len);
    auto finish = [&]() {
        ck(cudaMemcpyAsync(g.h_pack, g.d_pack->p, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost, cudaStreamPerThread));
        ple_gather_queued();  // the next block's PLE rows while this step runs on the GPU
        ck(cudaStreamSynchronize(cudaStreamPerThread));
        std::memcpy(&draft_conf, &g.h_pack[1], sizeof(float));
        return int(g.h_pack[0]);
    };
    if (it != g.execs.end()) {
        ck(cudaGraphLaunch(it->second, cudaStreamPerThread));
        tqllm::flashnext::touch_graph_lru(g.lru, key);
        mtp_att.len += n;
        if (mtp_att.qsa) mtp_att.qsa->advance_dpos(n);
        return finish();
    }
        const std::string nx = "blk." + std::to_string(L) + ".nextn.";
        ck(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        auto residual = std::make_unique<Device<float>>(Device<float>::View{}, g.d_res->p, size_t(n) * width);
        if (!cp.mtp_split_eh && tqllm_cuda::fn_mtp_embed_hnorm_cat(cp.gpu_embd_q5k(), g.d_toks->p, g.d_hin->p,
                                                                   cp.dense_device(nx + "enorm.weight"), cp.dense_device(nx + "hnorm.weight"),
                                                                   g.d_cat->p, h, c.hc, n, cp.gpu_embd_vocab(), float(cp.epsilon), nullptr)) {
            cp.project(nx + "eh_proj.weight", g.d_cat->p, residual->p, 2 * h, h, n * c.hc);
        } else {
            if (cp.gpu_embd_q5k())
                tqllm_cuda::fn_gather_q5k_rows_f32(cp.gpu_embd_q5k(), g.d_toks->p, g.d_de->p, h, n, cp.gpu_embd_vocab(), nullptr);
            tqllm_cuda::hc_norm(g.d_de->p, cp.dense_device(nx + "enorm.weight"), g.d_en->p, h, 1, n, float(cp.epsilon), nullptr);
            tqllm_cuda::hc_norm(g.d_hin->p, cp.dense_device(nx + "hnorm.weight"), g.d_hn->p, h, c.hc, n, float(cp.epsilon), nullptr);
            project_mtp_eh(cp, nx, g.d_en->p, g.d_hn->p, residual->p, n, g.d_cat ? g.d_cat->p : nullptr);
        }
        layer_forward_step(L, residual, n, nullptr, &mtp_att, *mtp_experts, nullptr, nullptr, true, g.d_pos->p, pos_bucket, g.pp->p,
                           sparse ? g.qsa_batch.get() : nullptr);
        ck(cudaMemcpyAsync(mtp_h->p, residual->p + size_t(n - 1) * width, size_t(width) * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        tqllm_cuda::hc_norm(residual->p + size_t(n - 1) * width, cp.dense_device(nx + "hc_head_norm.weight"), g.d_norm->p, h, c.hc, 1,
                            float(cp.epsilon), nullptr);
        mix_device(cp, nx + "hc_head_", g.d_norm->p, 1, g.d_out->p, nullptr);
        cp.draft_head_argmax_into(g.d_out->p, 1, g.d_head_in->p, g.d_logits->p, g.d_pack->p, g.noise_dev(), g.d_noise_scratch->p, 0);
        ck(cudaStreamEndCapture(cudaStreamPerThread, &cg));
        if (tqllm::flashnext::graph_test_hooks().fail_mtp_graph_oom > 0) {
            --tqllm::flashnext::graph_test_hooks().fail_mtp_graph_oom;
            void * tmp = nullptr;
            ck(cudaMalloc(&tmp, size_t(1) << 44));
        }
        ck(cudaGraphInstantiate(&exec, cg, 0));
        cudaGraphDestroy(cg); cg = nullptr;
        g_arena->used = arena_used;
        const bool keep = tqllm::flashnext::capture_cacheable(mallocs0, g_capture_mallocs);
        if (tqllm::debug_on("graphs"))
            std::fprintf(stderr, "tqllm: captured MTP step graph n=%d bucket=%d sparse=%d (%s, total %zu)\n", n, pos_bucket, sparse ? 1 : 0,
                         keep ? "kept" : "not kept: buffers outside the arena", g.execs.size() + (keep ? 1 : 0));
        ck(cudaGraphLaunch(exec, cudaStreamPerThread));
        if (keep) {
            const size_t cap = tqllm::flashnext::resolve_graph_cache_cap(true);
            tqllm::flashnext::insert_graph_lru(g.execs, g.lru, key, exec, cap);
            exec = nullptr;
            g.state_sig = mtp_graph_state_sig();
        }
        const int r = finish();
        if (!keep && exec) { ck(cudaGraphExecDestroy(exec)); exec = nullptr; g.fail = true; }  // would re-capture every step
        return r;
    } catch (const std::exception & e) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cudaStreamPerThread, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
            cudaGraph_t cap_cg = nullptr; (void) cudaStreamEndCapture(cudaStreamPerThread, &cap_cg);
            if (cap_cg) cudaGraphDestroy(cap_cg);
        }
        if (cg) { cudaGraphDestroy(cg); cg = nullptr; }
        if (exec) { cudaGraphExecDestroy(exec); exec = nullptr; }
        cudaGetLastError();
        (void) cudaStreamSynchronize(cudaStreamPerThread);
        g_arena->used = arena_used;
        mtp_att.len = saved_len;
        if (mtp_att.qsa && mtp_att.qsa->size() != saved_qsa) mtp_att.qsa->truncate(saved_qsa);
        g.fail = true;
        g.clear();
        g.qsa_batch.reset();
        if (tqllm::debug_on("graphs")) std::fprintf(stderr, "tqllm: MTP step graph capture failed (%s): eager from here\n", e.what());
        return -1;
    }
}

// the pinned double buffer mtp_kv_prefill streams prompt embeddings through; made at load (DecodeModel::mtp_emb_pinned):
// on first use its two 16 MB cudaHostAlloc calls took 15 ms of the first long prompt's TTFT (3090, nsys)
DecodeModel::MtpEmbPinned & DecodeModel::mtp_emb_pinned(int h) {
    static MtpEmbPinned mp;
    if (!mp.pin[0]) for (int i = 0; i < 2; ++i) {
        ck(cudaHostAlloc(reinterpret_cast<void **>(&mp.pin[i]), size_t(2048) * size_t(h) * sizeof(float), cudaHostAllocDefault));
        ck(cudaEventCreateWithFlags(&mp.done[i], cudaEventDisableTiming));
    }
    return mp;
}

void DecodeModel::mtp_kv_prefill(const std::vector<int> & tokens, const float * h_rows, int first_prompt_token, const float * emb) {
    const int n = int(tokens.size()), L = c.layers;
    const std::string nx = "blk." + std::to_string(L) + ".nextn.", prefix = "blk." + std::to_string(L) + ".";
    const int kvh = cp.attention_kvheads, ad = cp.attention_dim; const size_t row = size_t(kvh) * ad;
    AttentionState & a = mtp_att;
    if (!a.k) { PersistentAlloc keep; const int cap = kv_cap(a, cp.rt.kv_capacity); const size_t most = size_t(std::max(cap, cp.rt.kv_capacity_full)) * row * sizeof(__nv_bfloat16);
                const size_t kv_keep = size_t(fn_kv_host_keep(cp));
                const int world = cp.run.split && !cp.run.small_card ? int(cp.run.ranges.size()) : 1;
                const size_t max_rows = std::max(size_t(cap), size_t(cp.rt.kv_capacity_full));
                const bool allow_vmm = kv_host_enabled(&cp) &&
                                       tqllm::flashnext::kv_vmm_pages(tqllm::has_mma_m16n8(), max_rows, kv_keep, world,
                                                                      cp.run.parallel && cp.run.prompt_cache);
                const size_t init_dev_rows = allow_vmm ? kv_init_device_rows(cp, size_t(cap), kv_keep) : size_t(cap);
                a.k = std::make_unique<KvBuf>(size_t(cap) * row * sizeof(__nv_bfloat16), most, allow_vmm, init_dev_rows * row * sizeof(__nv_bfloat16));
                a.v = std::make_unique<KvBuf>(size_t(cap) * row * sizeof(__nv_bfloat16), most, allow_vmm, init_dev_rows * row * sizeof(__nv_bfloat16)); }
    require(a.len + n <= kv_cap(a, cp.rt.kv_capacity), "MTP KV exceeds the attention KV capacity");
    if (a.k->vmm) {
        a.k->ensure_range_on_device(row * sizeof(__nv_bfloat16), a.len, a.len + n, a.len);
        a.v->ensure_range_on_device(row * sizeof(__nv_bfloat16), a.len, a.len + n, a.len);
    }
    const float * attn_gamma = cp.dense_device(prefix + "hc_attn_norm.weight");
    const bool qsa_keys = cp.has_tensor(prefix + "indexer.k_proj.weight");
    // one piece: every MTP weight's fp16 copy is read once, so the call's scratch holds it (no dense pool)
    struct OnePass { bool & f; OnePass(bool & g, bool v) : f(g) { f = v; } ~OnePass() { f = false; } } one_pass{cp.rt.dhc.one_pass, n <= 2048};
    for (int d = 0; d < n; d += 2048) {
        const int m = std::min(2048, n - d); ArenaMark scratch;
        Device<float> res(size_t(m) * width);
        mtp_project_eh_input(cp, nx, tokens.data() + d, m, h_rows + size_t(d) * width, res.p,
                             !emb && img_rows.empty(), [&](Device<float> & de) {
            if (emb) {
                // through a pinned double buffer, queued on the stream: a pageable cudaMemcpy of each 2048-row block held the host
                // until the GPU drained (32K prompt: 16 x 7 ms of the 0.5 s between the first token and decode)
                auto & mp = mtp_emb_pinned(h); float * const * pin = mp.pin; cudaEvent_t * done = mp.done;
                const int b = (d / 2048) & 1;
                ck(cudaEventSynchronize(done[b]));  // the copy that last read this buffer has finished
                std::memcpy(pin[b], emb + size_t(d) * h, size_t(m) * h * sizeof(float));
                ck(cudaMemcpyAsync(de.p, pin[b], size_t(m) * h * sizeof(float), cudaMemcpyHostToDevice, nullptr));
                ck(cudaEventRecord(done[b], nullptr));
            } else {
                auto embedding = gather_token_embd(cp, tokens.data() + d, m);
                tqllm::flashnext::replace_image_embedding_rows(embedding, img_rows, img_emb, size_t(h), first_prompt_token + d);
                de.put(embedding);
            }
        });
        // the attention input as layer_forward makes it (hc_attn norm + mix)
        const bool hc_rs = tqllm::hc_row_scales_only(m, cp.is_bf16(prefix + "hc_attn_down.weight"), cp.is_bf16(prefix + "hc_attn_inject.weight"));
        Device<float> norm(hc_rs ? 1 : size_t(width) * m), mixed(size_t(h) * m), inject(size_t(c.hc) * m);
        Device<__nv_bfloat16> normb(size_t(width) * m);
        std::unique_ptr<Device<float>> rs; if (hc_rs) rs = std::make_unique<Device<float>>(size_t(c.hc) * m);
        if (hc_rs) tqllm_cuda::hc_norm_rs_bf16(res.p, attn_gamma, rs->p, normb.p, h, c.hc, m, float(cp.epsilon), nullptr);
        else tqllm_cuda::hc_norm_bf16(res.p, attn_gamma, norm.p, normb.p, h, c.hc, m, float(cp.epsilon), nullptr);
        mix_device(cp, prefix + "hc_attn_", norm.p, m, mixed.p, inject.p, normb.p, hc_rs ? res.p : nullptr, hc_rs ? rs->p : nullptr, hc_rs ? attn_gamma : nullptr);
        Device<float> k(size_t(m) * row), v(size_t(m) * row), kn(size_t(m) * row);
        const FnSharedA8 shared_a8_kv(cp, prefix, "attn_k.weight", "attn_v.weight", mixed.p, m);
        {
            const Checkpoint::SharedInput shared_in(cp, mixed.p, size_t(m) * h);
            cp.project(prefix + "attn_k.weight", mixed.p, k.p, h, kvh * ad, m);
            cp.project(prefix + "attn_v.weight", mixed.p, v.p, h, kvh * ad, m);
        }
        tqllm_cuda::fn_norm_rope(k.p, cp.dense_device(prefix + "attn_k_norm.weight"), kn.p, kvh, ad, m, a.len, cp.rotary, cp.theta,
                                float(cp.epsilon), false, nullptr);
        Device<__nv_bfloat16> kb(k.count), vb(v.count);
        tqllm_cuda::f32_to_bf16(kn.p, kb.p, kn.count, nullptr);
        tqllm_cuda::f32_to_bf16(v.p, vb.p, v.count, nullptr);
        ck(cudaMemcpyAsync(a.k->p + size_t(a.len) * row, kb.p, kb.count * sizeof(__nv_bfloat16), cudaMemcpyDefault, nullptr));
        ck(cudaMemcpyAsync(a.v->p + size_t(a.len) * row, vb.p, vb.count * sizeof(__nv_bfloat16), cudaMemcpyDefault, nullptr));
        if (qsa_keys) {  // the indexer keys as attention_core appends them
            if (!a.qsa) { PersistentAlloc keep; a.qsa = std::make_unique<tqllm_cuda::QsaIndexer>(kv_cap(a, cp.rt.kv_capacity), 4, 2048, 4, 128,
                              std::min(cp.rotary, 128), cp.theta, float(cp.epsilon)); }
            if (a.qsa->size() > a.len) a.qsa->truncate(a.len);
            Device<float> ik(size_t(m) * 128);
            cp.project(prefix + "indexer.k_proj.weight", mixed.p, ik.p, c.hidden, 128, m);
            a.qsa->append(ik.p, m, cp.dense_device(prefix + "indexer.k_norm.weight"), nullptr);
        }
        a.len += m;
    }
}

int DecodeModel::mtp_prefill(const std::vector<int> & tokens, const float * h_rows, const float * emb) {
    require(mtp_experts, "MTP not loaded (--mtp)");
    const int n = int(tokens.size()), L = c.layers;
    const std::string nx = "blk." + std::to_string(L) + ".nextn.";
    std::unique_ptr<Device<float>> residual;
    { PersistentAlloc keep; residual = std::make_unique<Device<float>>(size_t(n) * width); }
    {
        ArenaMark scratch;
        mtp_project_eh_input(cp, nx, tokens.data(), n, h_rows, residual->p, !emb, [&](Device<float> & de) {
            if (emb) ck(cudaMemcpy(de.p, emb, size_t(n) * size_t(h) * sizeof(float), cudaMemcpyHostToDevice));
            else de.put(gather_token_embd(cp, tokens.data(), n));
        });
    }
    prefill_layer(L, residual->p, n, nullptr, *mtp_experts, &mtp_att);
    ck(cudaMemcpyAsync(mtp_h->p, residual->p + size_t(n - 1) * width, size_t(width) * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
    ArenaMark scratch;
    Device<float> norm{size_t(width)}, out{size_t(h)};
    tqllm_cuda::hc_norm(residual->p + size_t(n - 1) * width, cp.dense_device(nx + "hc_head_norm.weight"), norm.p, h, c.hc, 1, float(cp.epsilon), nullptr);
    mix_device(cp, nx + "hc_head_", norm.p, 1, out.p, nullptr);
    return cp.draft_head_argmax_device(out.p, 1);
}

int DecodeModel::mtp_chain(int token) {
    const int d = mtp_batch({token}, mtp_h->p);
    mtp_att.len -= 1;
    return d;
}

bool DecodeModel::mtp_batch_async(const std::vector<int> & tokens, const float * h_rows) {
    if (tqllm::flashnext::eager_graph_debug() || mtp_pending || !mtp_experts || !spec) return false;
    using G = MtpGraphs;
    const int n = int(tokens.size()), L = c.layers;
    const bool embd_ready = cp.gpu_embd_q5k() != nullptr || cp.mtp_split_eh;
    auto & g = mtp_graphs;
    const int sparse_from = std::max(2048, cp.run.qsa_from);
    const bool sparse = mtp_att.len + n > sparse_from;
    const int mtp_cap = kv_cap(mtp_att, kv_capacity);
    const int pos_bucket = tqllm::flashnext::decode_pos_bucket(mtp_att.len + n, kv_capacity, sparse);
    const int tail_end = tqllm::flashnext::kv_step_rows_end(mtp_att.len, n, mtp_cap);  // the rows this call writes (fn_step)
    const size_t k_rb = mtp_att.k ? mtp_att.k->bytes / size_t(mtp_cap) : 0;
    const size_t v_rb = mtp_att.v ? mtp_att.v->bytes / size_t(mtp_cap) : 0;
    if (mtp_att.k && mtp_att.v) kv_decode_tail_to_device(mtp_att, k_rb, v_rb, mtp_att.len, tail_end);
    const bool kv_dev = mtp_att.k && mtp_att.v && mtp_att.k->range_on_device(k_rb, mtp_att.len, tail_end) &&
                        mtp_att.v->range_on_device(v_rb, mtp_att.len, tail_end);
    const bool split_blocks_mtp = tqllm::flashnext::split_blocks_mtp_graph(bool(cp.run.split), cp.run.head_only, cp.run.last_rank);
    if (!kv_dev || !tqllm::flashnext::mtp_graph_ok(n, G::kMaxN, false, g_arena && !g_persistent, cp.rt.hot_map != nullptr,
                                                  split_blocks_mtp, embd_ready, kv_dev, mtp_att.len,
                                                  mtp_cap, g.fail))
        return false;
    std::vector<int> slot_tmp;
    if (!mtp_experts->full_bank(L, slot_tmp) || !tqllm::flashnext::device_maps(n, c.topk, mtp_experts->slots(L), c.experts, spec))
        return false;
    if (sparse && mtp_att.qsa && !tqllm_cuda::qsa_tc_ok(cp.attention_heads, cp.attention_kvheads, cp.attention_dim)) return false;
    const void * ak = mtp_att.k->p, * av = mtp_att.v->p;
    const void * dk = mtp_att.dense_k ? mtp_att.dense_k->p : nullptr, * dv = mtp_att.dense_v ? mtp_att.dense_v->p : nullptr;
    const void * qr = mtp_att.qsa ? mtp_att.qsa->keys().raw() : nullptr;
    if (g.epoch != cp.rt.bank_epoch || g.kv_epoch != cp.rt.kv_epoch || g.arena_base != g_arena->base || g.cap != kv_capacity ||
        g.att_k != ak || g.att_v != av || g.dense_k != dk || g.dense_v != dv || g.qsa_raw != qr)
        return false;
    if (mtp_att.k->any_host() || mtp_att.v->any_host()) make_host_gather(cp, L);
    const std::tuple<int, int, int> key{n, pos_bucket, sparse ? 1 : 0};
    auto it = g.execs.find(key);
    if (it == g.execs.end()) return false;
    if (!cp.gpu_embd_q5k() && (!g.h_de || !g.d_de)) return false;
    if (mtp_att.qsa && mtp_att.qsa->size() > mtp_att.len) mtp_att.qsa->truncate(mtp_att.len);
    upload_mtp_graph_inputs(cp, g, tokens, h_rows, mtp_att.len);
    ck(cudaGraphLaunch(it->second, cudaStreamPerThread));
    ck(cudaMemcpyAsync(g.h_pack, g.d_pack->p, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    mtp_att.len += n;
    if (mtp_att.qsa) mtp_att.qsa->advance_dpos(n);
    ple_gather_queued();  // overlap host PLE gather for next block while MTP graph runs on GPU
    mtp_pending = true;
    return true;
}

int DecodeModel::mtp_batch_end() {
    if (!mtp_pending) return -1;
    mtp_pending = false;
    ck(cudaStreamSynchronize(cudaStreamPerThread));
    std::memcpy(&draft_conf, &mtp_graphs.h_pack[1], sizeof(float));
    return int(mtp_graphs.h_pack[0]);
}

std::vector<int> DecodeModel::mtp_batch_multi(const std::vector<DecodeModel *> & ms, const std::vector<std::vector<int>> & toks,
                                 const std::vector<const float *> & hs) {
    require(mtp_experts, "MTP not loaded (--mtp)");
    std::vector<int> result(ms.size());
    const int cap = std::max(1, mtp_experts->slots() / c.topk);
    for (size_t g0 = 0; g0 < ms.size();) {
        size_t g1 = g0; int N = 0;
        while (g1 < ms.size() && (g1 == g0 || N + int(toks[g1].size()) <= cap)) N += int(toks[g1++].size());
        const int L = c.layers; const std::string nx = "blk." + std::to_string(L) + ".nextn.";
        std::vector<Seg> segs; std::vector<uint64_t> rows;
        for (size_t i = g0, off = 0; i < g1; ++i) { segs.push_back({ms[i], int(off), int(toks[i].size())}); off += toks[i].size(); rows.insert(rows.end(), toks[i].begin(), toks[i].end()); }
        const auto embedding = cp.file("token_embd.weight").gather_rows("token_embd.weight", rows);
        Device<float> de(embedding.size()), en(embedding.size()), hn(size_t(N) * width); de.put(embedding);
        tqllm_cuda::hc_norm(de.p, cp.dense_device(nx + "enorm.weight"), en.p, h, 1, N, float(cp.epsilon), nullptr);
        for (size_t i = g0; i < g1; ++i) {
            const auto & sg = segs[i - g0];
            tqllm_cuda::hc_norm(hs[i], cp.dense_device(nx + "hnorm.weight"), hn.p + size_t(sg.off) * width, h, c.hc, sg.n, float(cp.epsilon), nullptr);
        }
        auto residual = std::make_unique<Device<float>>(size_t(N) * width);
        project_mtp_eh(cp, nx, en.p, hn.p, residual->p, N);
        layer_forward(L, residual, N, nullptr, nullptr, *mtp_experts, &segs);
        // every sequence's draft head in one launch and one readback (a readback per sequence drained the stream each
        // time: ~15 synchronous copies per np 2 step, 3090 nsys 11-03)
        Device<float> outs(size_t(g1 - g0) * h);
        for (size_t i = g0; i < g1; ++i) {
            const auto & sg = segs[i - g0]; DecodeModel & m = *sg.m;
            const float * last = residual->p + size_t(sg.off + sg.n - 1) * width;
            ck(cudaMemcpyAsync(m.mtp_h->p, last, size_t(width) * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
            Device<float> norm{size_t(width)};
            tqllm_cuda::hc_norm(last, cp.dense_device(nx + "hc_head_norm.weight"), norm.p, h, c.hc, 1, float(cp.epsilon), nullptr);
            mix_device(cp, nx + "hc_head_", norm.p, 1, outs.p + size_t(i - g0) * h, nullptr);
        }
        const auto best = cp.draft_head_argmax_many(outs.p, int(g1 - g0));
        for (size_t i = g0; i < g1; ++i) result[i] = best[i - g0];
        g0 = g1;
    }
    return result;
}

std::vector<std::vector<int>> DecodeModel::mtp_drafts_multi(const std::vector<DecodeModel *> & ms, const std::vector<int> & d1, int count) {
    std::vector<std::vector<int>> d(ms.size());
    if (count <= 0) return d;  // drafts=0: plain decode (the length fix-up below assumes at least one draft)
    for (size_t i = 0; i < ms.size(); ++i) d[i] = {d1[i]};
    std::vector<std::unique_ptr<Device<float>>> hc(ms.size());
    for (auto & x : hc) x = std::make_unique<Device<float>>(size_t(width));
    for (int k = 1; k < count; ++k) {
        std::vector<std::vector<int>> t(ms.size()); std::vector<const float *> hp(ms.size());
        for (size_t i = 0; i < ms.size(); ++i) {
            ck(cudaMemcpyAsync(hc[i]->p, ms[i]->mtp_h->p, size_t(width) * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
            t[i] = {d[i].back()}; hp[i] = hc[i]->p;
        }
        const auto r = mtp_batch_multi(ms, t, hp);
        for (size_t i = 0; i < ms.size(); ++i) d[i].push_back(r[i]);
    }
    for (auto * m : ms) m->mtp_att.len -= count - 1;
    return d;
}

bool DecodeModel::mtp_draft_chain_graph(int d1, int steps, std::vector<int> & out, float tau) {
    using G = MtpGraphs;
    if (tqllm::flashnext::eager_graph_debug() || steps < 2 || steps > G::kMaxChain || !spec || !g_arena || g_persistent || cp.rt.hot_map || cp.run.split ||
        !cp.gpu_embd_q5k() || !mtp_experts || h > 4096 || (h % 256) != 0 || cp.mtp_split_eh)
        return false;
    auto & g = mtp_graphs;
    if (g.fail) return false;
    const int L = c.layers;
    const int mtp_cap = kv_cap(mtp_att, kv_capacity);
    if (mtp_att.len + steps > mtp_cap) return false;
    const int sparse_from = std::max(2048, cp.run.qsa_from);
    const bool sparse = mtp_att.len + 1 > sparse_from;
    if ((mtp_att.len + steps > sparse_from) != sparse) return false;
    const int pos_bucket = tqllm::flashnext::decode_pos_bucket(mtp_att.len + 1, kv_capacity, sparse);
    if (tqllm::flashnext::decode_pos_bucket(mtp_att.len + steps, kv_capacity, sparse) != pos_bucket) return false;
    const int tail_end = tqllm::flashnext::kv_step_rows_end(mtp_att.len, steps, mtp_cap);  // the rows the chain writes
    const size_t k_rb = mtp_att.k ? mtp_att.k->bytes / size_t(mtp_cap) : 0;
    const size_t v_rb = mtp_att.v ? mtp_att.v->bytes / size_t(mtp_cap) : 0;
    if (mtp_att.k && mtp_att.v) kv_decode_tail_to_device(mtp_att, k_rb, v_rb, mtp_att.len, tail_end);
    if (!mtp_att.k || !mtp_att.v || !mtp_att.k->range_on_device(k_rb, mtp_att.len, tail_end) ||
        !mtp_att.v->range_on_device(v_rb, mtp_att.len, tail_end))
        return false;
    std::vector<int> slot_tmp;
    if (!mtp_experts->full_bank(L, slot_tmp) || !tqllm::flashnext::device_maps(1, c.topk, mtp_experts->slots(L), c.experts, spec))
        return false;
    if (sparse && mtp_att.qsa && !tqllm_cuda::qsa_tc_ok(cp.attention_heads, cp.attention_kvheads, cp.attention_dim)) return false;
    const void * ak = mtp_att.k->p, * av = mtp_att.v->p;
    const void * dk = mtp_att.dense_k ? mtp_att.dense_k->p : nullptr, * dv = mtp_att.dense_v ? mtp_att.dense_v->p : nullptr;
    const void * qr = mtp_att.qsa ? mtp_att.qsa->keys().raw() : nullptr;
    if (g.epoch != cp.rt.bank_epoch || g.kv_epoch != cp.rt.kv_epoch || g.arena_base != g_arena->base || g.cap != kv_capacity ||
        g.att_k != ak || g.att_v != av || g.dense_k != dk || g.dense_v != dv || g.qsa_raw != qr) {
        g.clear();
        g.epoch = cp.rt.bank_epoch; g.kv_epoch = cp.rt.kv_epoch; g.arena_base = g_arena->base; g.cap = kv_capacity;
        g.att_k = ak; g.att_v = av; g.dense_k = dk; g.dense_v = dv; g.qsa_raw = qr;
    }
    if (mtp_att.k->any_host() || mtp_att.v->any_host()) make_host_gather(cp, L);
    const std::tuple<int, int, int> key{steps, pos_bucket, sparse ? 1 : 0};
    auto it = g.chain_execs.find(key);
    if (it == g.chain_execs.end() && g.chain_seen.insert(key).second) return false;
    if (mtp_att.qsa && mtp_att.qsa->size() > mtp_att.len) mtp_att.qsa->truncate(mtp_att.len);
    const int saved_len = mtp_att.len, saved_qsa = mtp_att.qsa ? mtp_att.qsa->size() : 0;
    const size_t arena_used = g_arena->used, mallocs0 = g_capture_mallocs;
    auto launch_and_unpack = [&](cudaGraphExec_t exec) {
        *g.h_toks = d1;
        for (int st = 0; st < steps; ++st) g.h_pos_chain[st] = saved_len + st;
        ck(cudaMemcpyAsync(g.d_toks->p, g.h_toks, sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
        ck(cudaMemcpyAsync(g.d_pos_chain->p, g.h_pos_chain, size_t(steps) * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
        ck(cudaGraphLaunch(exec, cudaStreamPerThread));
        ck(cudaMemcpyAsync(g.h_chain_packs, g.d_chain_packs->p, size_t(2 * steps) * sizeof(uint32_t), cudaMemcpyDeviceToHost, cudaStreamPerThread));
        ck(cudaStreamSynchronize(cudaStreamPerThread));
        for (int st = 0; st < steps; ++st) {
            out.push_back(int(g.h_chain_packs[2 * st]));
            std::memcpy(&draft_conf, &g.h_chain_packs[2 * st + 1], sizeof(float));
            if (!tqllm::flashnext::keep_drafting(tau, draft_conf)) break;
        }
        if (mtp_att.qsa && mtp_att.qsa->size() > saved_len) mtp_att.qsa->truncate(saved_len);
    };
    if (it != g.chain_execs.end()) {
        launch_and_unpack(it->second);
        return true;
    }
    cudaGraph_t cg = nullptr;
    cudaGraphExec_t exec = nullptr;
    try {
        {
            PersistentAlloc keep;
            constexpr int MN = G::kMaxN, MC = G::kMaxChain;
            if (!g.d_toks) g.d_toks = std::make_unique<Device<int>>(MN);
            if (!g.d_pos) g.d_pos = std::make_unique<Device<int>>(1);
            if (!g.d_pos_chain) g.d_pos_chain = std::make_unique<Device<int>>(MC);
            if (!g.d_hin) g.d_hin = std::make_unique<Device<float>>(size_t(MN) * width);
            if (!g.d_cat) g.d_cat = std::make_unique<Device<float>>(size_t(MN) * c.hc * 2 * h);
            if (!g.d_res) g.d_res = std::make_unique<Device<float>>(size_t(MN) * width);
            if (!g.pp) g.pp = std::make_unique<Device<float>>(size_t(MN) * width);
            if (!g.d_norm) g.d_norm = std::make_unique<Device<float>>(size_t(width));
            if (!g.d_out) g.d_out = std::make_unique<Device<float>>(size_t(h));
            if (!g.d_head_in) g.d_head_in = std::make_unique<Device<__half>>(size_t(h));
            if (!g.d_logits || g.d_logits->count < size_t(cp.draft_head_rows())) g.d_logits = std::make_unique<Device<float>>(size_t(cp.draft_head_rows()));
            if (!g.d_pack) g.d_pack = std::make_unique<Device<uint32_t>>(2 + tqllm_cuda::kFnSoftmaxPeakScratch);
            ensure_draft_noise(g);
            if (!g.d_chain_packs) g.d_chain_packs = std::make_unique<Device<uint32_t>>(2 * MC);
            if (!g.h_toks) ck(cudaHostAlloc(&g.h_toks, size_t(MN) * sizeof(int), cudaHostAllocDefault));
            if (!g.h_pos) ck(cudaHostAlloc(&g.h_pos, sizeof(int), cudaHostAllocDefault));
            if (!g.h_pack) ck(cudaHostAlloc(&g.h_pack, 2 * sizeof(uint32_t), cudaHostAllocDefault));
            if (!g.h_pos_chain) ck(cudaHostAlloc(&g.h_pos_chain, MC * sizeof(int), cudaHostAllocDefault));
            if (!g.h_chain_packs) ck(cudaHostAlloc(&g.h_chain_packs, 2 * MC * sizeof(uint32_t), cudaHostAllocDefault));
            if (mtp_att.qsa) {
                mtp_att.qsa->reserve_dpos(MN, cudaStreamPerThread);
                mtp_att.qsa->prepare_rope(tqllm::flashnext::graph_prepare_rope_last(saved_len, steps, kv_capacity), cudaStreamPerThread);
            }
            if (sparse && (!g.qsa_batch || g.qsa_batch->max_blocks < (kv_capacity + 3) / 4 || !g.qsa_batch->lean)) {
                g.qsa_batch.reset();
                g.qsa_batch = std::make_unique<tqllm_cuda::QsaBatchScratch>(MN, kv_capacity, 4, 2048);
                if (!g.qsa_batch->lean) { g.fail = true; return false; }
            }
        }
        const std::string nx = "blk." + std::to_string(L) + ".nextn.";
        ck(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        for (int st = 0; st < steps; ++st) {
            const int * tok_ptr = (st == 0) ? g.d_toks->p : reinterpret_cast<const int *>(g.d_chain_packs->p + 2 * (st - 1));
            const int * pos_ptr = g.d_pos_chain->p + st;
            if (!tqllm_cuda::fn_mtp_embed_hnorm_cat(cp.gpu_embd_q5k(), tok_ptr, mtp_h->p,
                                                    cp.dense_device(nx + "enorm.weight"), cp.dense_device(nx + "hnorm.weight"),
                                                    g.d_cat->p, h, c.hc, 1, cp.gpu_embd_vocab(), float(cp.epsilon), nullptr)) {
                throw std::runtime_error("mtp_draft_chain_graph: fn_mtp_embed_hnorm_cat unavailable");
            }
            auto residual = std::make_unique<Device<float>>(Device<float>::View{}, g.d_res->p, size_t(width));
            cp.project(nx + "eh_proj.weight", g.d_cat->p, residual->p, 2 * h, h, c.hc);
            layer_forward_step(L, residual, 1, nullptr, &mtp_att, *mtp_experts, nullptr, nullptr, true, pos_ptr, pos_bucket, g.pp->p,
                               sparse ? g.qsa_batch.get() : nullptr);
            ck(cudaMemcpyAsync(mtp_h->p, residual->p, size_t(width) * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
            tqllm_cuda::hc_norm(residual->p, cp.dense_device(nx + "hc_head_norm.weight"), g.d_norm->p, h, c.hc, 1, float(cp.epsilon), nullptr);
            mix_device(cp, nx + "hc_head_", g.d_norm->p, 1, g.d_out->p, nullptr);
            cp.draft_head_argmax_into(g.d_out->p, 1, g.d_head_in->p, g.d_logits->p, g.d_pack->p, g.noise_dev(), g.d_noise_scratch->p, st);
            ck(cudaMemcpyAsync(g.d_chain_packs->p + 2 * st, g.d_pack->p, 2 * sizeof(uint32_t), cudaMemcpyDeviceToDevice, nullptr));
            mtp_att.len += 1;
            if (mtp_att.qsa) mtp_att.qsa->advance_dpos(1);
        }
        ck(cudaStreamEndCapture(cudaStreamPerThread, &cg));
        mtp_att.len = saved_len;
        if (mtp_att.qsa && mtp_att.qsa->size() != saved_qsa) mtp_att.qsa->truncate(saved_qsa);
        ck(cudaGraphInstantiate(&exec, cg, 0));
        cudaGraphDestroy(cg); cg = nullptr;
        g_arena->used = arena_used;
        const bool keep = tqllm::flashnext::capture_cacheable(mallocs0, g_capture_mallocs);
        if (!keep) {
            ck(cudaGraphExecDestroy(exec)); exec = nullptr;
            g.fail = true;
            return false;
        }
        g.chain_execs.emplace(key, exec);
        g.state_sig = mtp_graph_state_sig();
        launch_and_unpack(exec);
        return true;
    } catch (const std::exception & e) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cudaStreamPerThread, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
            cudaGraph_t cap_cg = nullptr; (void) cudaStreamEndCapture(cudaStreamPerThread, &cap_cg);
            if (cap_cg) cudaGraphDestroy(cap_cg);
        }
        if (cg) { cudaGraphDestroy(cg); cg = nullptr; }
        if (exec) { cudaGraphExecDestroy(exec); exec = nullptr; }
        cudaGetLastError();
        (void) cudaStreamSynchronize(cudaStreamPerThread);
        g_arena->used = arena_used;
        mtp_att.len = saved_len;
        if (mtp_att.qsa && mtp_att.qsa->size() != saved_qsa) mtp_att.qsa->truncate(saved_qsa);
        g.fail = true;
        g.clear();
        g.qsa_batch.reset();
        if (tqllm::debug_on("graphs")) std::fprintf(stderr, "tqllm: MTP draft chain graph failed (%s): eager fallback\n", e.what());
        return false;
    }
}

std::vector<int> DecodeModel::mtp_drafts(int d1, int count) {
    if (count <= 0) return {};  // drafts=0: plain decode (the length fix-up below assumes at least one draft)
    std::vector<int> d{d1};
    // cp.run.draft_tau = t: stop drafting once the last draft's top probability is below t (at least one draft). The verify
    // output does not depend on the block length (greedy text identical for drafts 2-5), so the text is unchanged.
    const float tau = cp.run.draft_tau;
    if (count >= 3 && tqllm::flashnext::keep_drafting(tau, draft_conf) && gpu_ple_active()) {
        if (mtp_draft_chain_graph(d1, count - 1, d, tau)) return d;
    }
    for (int i = 1; i < count && tqllm::flashnext::keep_drafting(tau, draft_conf); ++i) {
        if (!gpu_ple_active()) ple_queue(d.back());  // host fallback: gather PLE rows while this draft runs
        d.push_back(mtp_batch({d.back()}, mtp_h->p));
    }
    mtp_att.len -= int(d.size()) - 1;
    return d;
}
