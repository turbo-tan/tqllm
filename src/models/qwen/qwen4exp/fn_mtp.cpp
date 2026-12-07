// Flash-Next MTP drafting: the MTP layer on prompt rows (catch-up) and drafts from its own output.
#include <cstring>
#include "fn_model.hpp"
#include "core/device_caps.hpp"
#include "decode_rules.hpp"

int DecodeModel::mtp_batch(const std::vector<int> & tokens, const float * h_rows, int first_prompt_token) {
    require(mtp_experts, "MTP not loaded (--mtp)");
    const int n = int(tokens.size()), L = c.layers;
    const std::string nx = "blk." + std::to_string(L) + ".nextn.";
    if (const int r = mtp_batch_graph(tokens, h_rows, first_prompt_token); r >= 0) return r;
    std::vector<uint64_t> rows(tokens.begin(), tokens.end());
    auto embedding = cp.file("token_embd.weight").gather_rows("token_embd.weight", rows);
    if (first_prompt_token >= 0)
        tqllm::flashnext::replace_image_embedding_rows(embedding, img_rows, img_emb, size_t(h), first_prompt_token);
    Device<float> de(embedding.size()), en(embedding.size()), hn(size_t(n) * width), cat(size_t(n) * c.hc * 2 * h); de.put(embedding);
    tqllm_cuda::hc_norm(de.p, cp.dense_device(nx + "enorm.weight"), en.p, h, 1, n, float(cp.epsilon), nullptr);
    tqllm_cuda::hc_norm(h_rows, cp.dense_device(nx + "hnorm.weight"), hn.p, h, c.hc, n, float(cp.epsilon), nullptr);
    for (int sidx = 0; sidx < c.hc; ++sidx)
        ck(cudaMemcpy2DAsync(cat.p + size_t(sidx) * 2 * h, size_t(c.hc) * 2 * h * sizeof(float), en.p, size_t(h) * sizeof(float),
                             size_t(h) * sizeof(float), size_t(n), cudaMemcpyDeviceToDevice, nullptr));
    ck(cudaMemcpy2DAsync(cat.p + h, size_t(2) * h * sizeof(float), hn.p, size_t(h) * sizeof(float), size_t(h) * sizeof(float),
                         size_t(n) * c.hc, cudaMemcpyDeviceToDevice, nullptr));
    auto residual = std::make_unique<Device<float>>(size_t(n) * width);
    cp.project(nx + "eh_proj.weight", cat.p, residual->p, 2 * h, h, n * c.hc);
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
    using G = MtpGraphs;
    const int n = int(tokens.size()), L = c.layers;
    auto & g = mtp_graphs;
    const bool kv_dev = mtp_att.k && mtp_att.v && !mtp_att.k->any_host() && !mtp_att.v->any_host();
    auto eager = [&](const char * why) {  // TQLLM_DEBUG=graphs: why an MTP step ran eager (once per reason)
        static std::set<std::string> said;
        if (tqllm::debug_on("graphs") && said.insert(why).second) std::fprintf(stderr, "tqllm: MTP step eager: %s\n", why);
        return -1;
    };
    if (spec && first_prompt_token < 0 && !kv_dev) return eager("MTP K/V on the host");
    if (!spec || !tqllm::flashnext::mtp_graph_ok(n, G::kMaxN, first_prompt_token >= 0, g_arena && !g_persistent, cp.rt.hot_map != nullptr,
                                                 bool(cp.run.split), cp.gpu_embd_q5k() != nullptr, kv_dev, mtp_att.len,
                                                 kv_cap(mtp_att, kv_capacity), g.fail))
        return spec && first_prompt_token < 0 && n <= G::kMaxN ? eager(g.fail ? "an earlier capture failed" : "no arena, hot/cold, --split, no device embedding table or no K/V room") : -1;
    const int sparse_from = std::max(2048, cp.run.qsa_from);
    const bool sparse = mtp_att.len + n > sparse_from;
    std::vector<int> slot_tmp;
    if (!mtp_experts->full_bank(L, slot_tmp) || !tqllm::flashnext::device_maps(n, c.topk, mtp_experts->slots(L), c.experts, spec))
        return eager(("MTP experts not all resident (bank " + std::string(mtp_experts->bank_ready(L) ? "partial" : "missing") + ", " +
                      std::to_string(mtp_experts->slots(L)) + " slots)").c_str());
    if (sparse && mtp_att.qsa && !tqllm_cuda::qsa_tc_ok(cp.attention_heads, cp.attention_kvheads, cp.attention_dim)) return eager("no QSA tensor-core path");
    const void * ak = mtp_att.k->p, * av = mtp_att.v->p;
    const void * dk = mtp_att.dense_k ? mtp_att.dense_k->p : nullptr, * dv = mtp_att.dense_v ? mtp_att.dense_v->p : nullptr;
    const void * qr = mtp_att.qsa ? mtp_att.qsa->keys().raw() : nullptr;
    if (g.epoch != cp.rt.bank_epoch || g.arena_base != g_arena->base || g.cap != kv_capacity || g.att_k != ak || g.att_v != av ||
        g.dense_k != dk || g.dense_v != dv || g.qsa_raw != qr) {
        g.clear();
        g.epoch = cp.rt.bank_epoch; g.arena_base = g_arena->base; g.cap = kv_capacity;
        g.att_k = ak; g.att_v = av; g.dense_k = dk; g.dense_v = dv; g.qsa_raw = qr;
    }
    const int pos_bucket = tqllm::flashnext::decode_pos_bucket(mtp_att.len + n, kv_capacity, sparse);
    const std::tuple<int, int, int> key{n, pos_bucket, sparse ? 1 : 0};
    auto it = g.execs.find(key);
    if (it == g.execs.end() && g.seen.insert(key).second) return -1;
    if (mtp_att.qsa && mtp_att.qsa->size() > mtp_att.len) mtp_att.qsa->truncate(mtp_att.len);
    if (it == g.execs.end()) {
        PersistentAlloc keep;
        constexpr int MN = G::kMaxN;
        if (!g.d_toks) g.d_toks = std::make_unique<Device<int>>(MN);
        if (!g.d_pos) g.d_pos = std::make_unique<Device<int>>(1);
        if (!g.d_hin) g.d_hin = std::make_unique<Device<float>>(size_t(MN) * width);
        if (!g.d_de) g.d_de = std::make_unique<Device<float>>(size_t(MN) * h);
        if (!g.d_en) g.d_en = std::make_unique<Device<float>>(size_t(MN) * h);
        if (!g.d_hn) g.d_hn = std::make_unique<Device<float>>(size_t(MN) * width);
        if (!g.d_cat) g.d_cat = std::make_unique<Device<float>>(size_t(MN) * c.hc * 2 * h);
        if (!g.d_res) g.d_res = std::make_unique<Device<float>>(size_t(MN) * width);
        if (!g.pp) g.pp = std::make_unique<Device<float>>(size_t(MN) * width);
        if (!g.d_norm) g.d_norm = std::make_unique<Device<float>>(size_t(width));
        if (!g.d_out) g.d_out = std::make_unique<Device<float>>(size_t(h));
        if (!g.d_head_in) g.d_head_in = std::make_unique<Device<__half>>(size_t(h));
        if (!g.d_logits || g.d_logits->count < size_t(cp.draft_head_rows())) g.d_logits = std::make_unique<Device<float>>(size_t(cp.draft_head_rows()));
        if (!g.d_pack) g.d_pack = std::make_unique<Device<uint32_t>>(2 + tqllm_cuda::kFnSoftmaxPeakScratch);
        if (!g.h_toks) ck(cudaHostAlloc(&g.h_toks, size_t(MN) * sizeof(int), cudaHostAllocDefault));
        if (!g.h_pos) ck(cudaHostAlloc(&g.h_pos, sizeof(int), cudaHostAllocDefault));
        if (!g.h_pack) ck(cudaHostAlloc(&g.h_pack, 2 * sizeof(uint32_t), cudaHostAllocDefault));
        if (mtp_att.qsa) {
            mtp_att.qsa->reserve_dpos(MN, cudaStreamPerThread);
            mtp_att.qsa->prepare_rope(std::max(mtp_att.len + n + 64, kv_capacity + 64), cudaStreamPerThread);
        }
        if (sparse && (!g.qsa_batch || g.qsa_batch->max_blocks < (kv_capacity + 3) / 4 || !g.qsa_batch->lean)) {
            g.qsa_batch.reset();
            g.qsa_batch = std::make_unique<tqllm_cuda::QsaBatchScratch>(MN, kv_capacity, 4, 2048);
            if (!g.qsa_batch->lean) { g.fail = true; return eager("QSA batch scratch not lean"); }
        }
    }
    std::copy(tokens.begin(), tokens.end(), g.h_toks);
    *g.h_pos = mtp_att.len;
    ck(cudaMemcpyAsync(g.d_toks->p, g.h_toks, size_t(n) * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    ck(cudaMemcpyAsync(g.d_pos->p, g.h_pos, sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    ck(cudaMemcpyAsync(g.d_hin->p, h_rows, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    auto finish = [&]() {
        ck(cudaMemcpyAsync(g.h_pack, g.d_pack->p, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost, cudaStreamPerThread));
        ple_gather_queued();  // the next block's PLE rows while this step runs on the GPU
        ck(cudaStreamSynchronize(cudaStreamPerThread));
        std::memcpy(&draft_conf, &g.h_pack[1], sizeof(float));
        return cp.draft_head_token(g.h_pack[0]);
    };
    if (it != g.execs.end()) {
        ck(cudaGraphLaunch(it->second, cudaStreamPerThread));
        mtp_att.len += n;
        if (mtp_att.qsa) mtp_att.qsa->advance_dpos(n);
        return finish();
    }
    const std::string nx = "blk." + std::to_string(L) + ".nextn.";
    const int saved_len = mtp_att.len, saved_qsa = mtp_att.qsa ? mtp_att.qsa->size() : 0;
    const size_t arena_used = g_arena->used, mallocs0 = g_capture_mallocs;
    try {
        ck(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        tqllm_cuda::fn_gather_q5k_rows_f32(cp.gpu_embd_q5k(), g.d_toks->p, g.d_de->p, h, n, cp.gpu_embd_vocab(), nullptr);
        tqllm_cuda::hc_norm(g.d_de->p, cp.dense_device(nx + "enorm.weight"), g.d_en->p, h, 1, n, float(cp.epsilon), nullptr);
        tqllm_cuda::hc_norm(g.d_hin->p, cp.dense_device(nx + "hnorm.weight"), g.d_hn->p, h, c.hc, n, float(cp.epsilon), nullptr);
        for (int sidx = 0; sidx < c.hc; ++sidx)
            ck(cudaMemcpy2DAsync(g.d_cat->p + size_t(sidx) * 2 * h, size_t(c.hc) * 2 * h * sizeof(float), g.d_en->p, size_t(h) * sizeof(float),
                                 size_t(h) * sizeof(float), size_t(n), cudaMemcpyDeviceToDevice, nullptr));
        ck(cudaMemcpy2DAsync(g.d_cat->p + h, size_t(2) * h * sizeof(float), g.d_hn->p, size_t(h) * sizeof(float), size_t(h) * sizeof(float),
                             size_t(n) * c.hc, cudaMemcpyDeviceToDevice, nullptr));
        auto residual = std::make_unique<Device<float>>(Device<float>::View{}, g.d_res->p, size_t(n) * width);
        cp.project(nx + "eh_proj.weight", g.d_cat->p, residual->p, 2 * h, h, n * c.hc);
        layer_forward_step(L, residual, n, nullptr, &mtp_att, *mtp_experts, nullptr, nullptr, true, g.d_pos->p, pos_bucket, g.pp->p,
                           sparse ? g.qsa_batch.get() : nullptr);
        ck(cudaMemcpyAsync(mtp_h->p, residual->p + size_t(n - 1) * width, size_t(width) * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        tqllm_cuda::hc_norm(residual->p + size_t(n - 1) * width, cp.dense_device(nx + "hc_head_norm.weight"), g.d_norm->p, h, c.hc, 1,
                            float(cp.epsilon), nullptr);
        mix_device(cp, nx + "hc_head_", g.d_norm->p, 1, g.d_out->p, nullptr);
        cp.draft_head_argmax_into(g.d_out->p, 1, g.d_head_in->p, g.d_logits->p, g.d_pack->p);
        cudaGraph_t cg = nullptr;
        ck(cudaStreamEndCapture(cudaStreamPerThread, &cg));
        cudaGraphExec_t exec = nullptr;
        ck(cudaGraphInstantiate(&exec, cg, 0));
        ck(cudaGraphDestroy(cg));
        g_arena->used = arena_used;
        const bool keep = tqllm::flashnext::capture_cacheable(mallocs0, g_capture_mallocs);
        if (keep) { g.execs[key] = exec; full_graphs.state_sig = graph_state_sig(); }
        if (tqllm::debug_on("graphs"))
            std::fprintf(stderr, "tqllm: captured MTP step graph n=%d bucket=%d sparse=%d (%s, total %zu)\n", n, pos_bucket, sparse ? 1 : 0,
                         keep ? "kept" : "not kept: buffers outside the arena", g.execs.size());
        ck(cudaGraphLaunch(exec, cudaStreamPerThread));
        const int r = finish();
        if (!keep) { ck(cudaGraphExecDestroy(exec)); g.fail = true; }  // would re-capture every step
        return r;
    } catch (const std::exception & e) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cudaStreamPerThread, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
            cudaGraph_t cg = nullptr; (void) cudaStreamEndCapture(cudaStreamPerThread, &cg);
            if (cg) cudaGraphDestroy(cg);
        }
        cudaGetLastError();
        g_arena->used = arena_used;
        mtp_att.len = saved_len;
        if (mtp_att.qsa && mtp_att.qsa->size() != saved_qsa) mtp_att.qsa->truncate(saved_qsa);
        g.fail = true;
        if (tqllm::debug_on("graphs")) std::fprintf(stderr, "tqllm: MTP step graph capture failed (%s): eager from here\n", e.what());
        return -1;
    }
}

void DecodeModel::mtp_kv_prefill(const std::vector<int> & tokens, const float * h_rows, int first_prompt_token, const float * emb) {
    const int n = int(tokens.size()), L = c.layers;
    const std::string nx = "blk." + std::to_string(L) + ".nextn.", prefix = "blk." + std::to_string(L) + ".";
    const int kvh = cp.attention_kvheads, ad = cp.attention_dim; const size_t row = size_t(kvh) * ad;
    AttentionState & a = mtp_att;
    if (!a.k) { PersistentAlloc keep; const int cap = kv_cap(a, cp.rt.kv_capacity); const size_t most = size_t(std::max(cap, cp.rt.kv_capacity_full)) * row * sizeof(__nv_bfloat16);
                const size_t kv_keep = tqllm::flashnext::default_kv_host_keep(cp.run.small_card, std::getenv("TQFN_KV_HOST_KEEP"));
                const int world = cp.run.split && !cp.run.small_card ? int(cp.run.ranges.size()) : 1;
                const size_t max_rows = std::max(size_t(cap), size_t(cp.rt.kv_capacity_full));
                const bool allow_vmm = kv_host_enabled(&cp) &&
                                       (tqllm::has_mma_m16n8() || tqllm::flashnext::kv_host_moves(max_rows, kv_keep, world));
                a.k = std::make_unique<KvBuf>(size_t(cap) * row * sizeof(__nv_bfloat16), most, allow_vmm); a.v = std::make_unique<KvBuf>(size_t(cap) * row * sizeof(__nv_bfloat16), most, allow_vmm); }
    require(a.len + n <= kv_cap(a, cp.rt.kv_capacity), "MTP KV exceeds the attention KV capacity");
    const float * attn_gamma = cp.dense_device(prefix + "hc_attn_norm.weight");
    const bool qsa_keys = cp.has_tensor(prefix + "indexer.k_proj.weight");
    for (int d = 0; d < n; d += 2048) {
        const int m = std::min(2048, n - d); ArenaMark scratch;
        Device<float> de(size_t(m) * h), en(size_t(m) * h), hn(size_t(m) * width), cat(size_t(m) * c.hc * 2 * h), res(size_t(m) * width);
        if (emb) {
            // through a pinned double buffer, queued on the stream: a pageable cudaMemcpy of each 2048-row block held the host
            // until the GPU drained (32K prompt: 16 x 7 ms of the 0.5 s between the first token and decode)
            static float * pin[2] = {}; static cudaEvent_t done[2] = {};
            if (!pin[0]) for (int i = 0; i < 2; ++i) {
                ck(cudaHostAlloc(reinterpret_cast<void **>(&pin[i]), size_t(2048) * h * sizeof(float), cudaHostAllocDefault));
                ck(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming));
            }
            const int b = (d / 2048) & 1;
            ck(cudaEventSynchronize(done[b]));  // the copy that last read this buffer has finished
            std::memcpy(pin[b], emb + size_t(d) * h, size_t(m) * h * sizeof(float));
            ck(cudaMemcpyAsync(de.p, pin[b], size_t(m) * h * sizeof(float), cudaMemcpyHostToDevice, nullptr));
            ck(cudaEventRecord(done[b], nullptr));
        } else {
            std::vector<uint64_t> ids(tokens.begin() + d, tokens.begin() + d + m);
            auto embedding = cp.file("token_embd.weight").gather_rows("token_embd.weight", ids);
            tqllm::flashnext::replace_image_embedding_rows(embedding, img_rows, img_emb, size_t(h), first_prompt_token + d);
            de.put(embedding);
        }
        tqllm_cuda::hc_norm(de.p, cp.dense_device(nx + "enorm.weight"), en.p, h, 1, m, float(cp.epsilon), nullptr);
        tqllm_cuda::hc_norm(h_rows + size_t(d) * width, cp.dense_device(nx + "hnorm.weight"), hn.p, h, c.hc, m, float(cp.epsilon), nullptr);
        for (int sidx = 0; sidx < c.hc; ++sidx)
            ck(cudaMemcpy2DAsync(cat.p + size_t(sidx) * 2 * h, size_t(c.hc) * 2 * h * sizeof(float), en.p, size_t(h) * sizeof(float),
                                 size_t(h) * sizeof(float), size_t(m), cudaMemcpyDeviceToDevice, nullptr));
        ck(cudaMemcpy2DAsync(cat.p + h, size_t(2) * h * sizeof(float), hn.p, size_t(h) * sizeof(float), size_t(h) * sizeof(float),
                             size_t(m) * c.hc, cudaMemcpyDeviceToDevice, nullptr));
        cp.project(nx + "eh_proj.weight", cat.p, res.p, 2 * h, h, m * c.hc);
        // the attention input as layer_forward makes it (hc_attn norm + mix)
        const bool hc_rs = tqllm::hc_row_scales_only(m, cp.is_bf16(prefix + "hc_attn_down.weight"), cp.is_bf16(prefix + "hc_attn_inject.weight"));
        Device<float> norm(hc_rs ? 1 : size_t(width) * m), mixed(size_t(h) * m), inject(size_t(c.hc) * m);
        Device<__nv_bfloat16> normb(size_t(width) * m);
        std::unique_ptr<Device<float>> rs; if (hc_rs) rs = std::make_unique<Device<float>>(size_t(c.hc) * m);
        if (hc_rs) tqllm_cuda::hc_norm_rs_bf16(res.p, attn_gamma, rs->p, normb.p, h, c.hc, m, float(cp.epsilon), nullptr);
        else tqllm_cuda::hc_norm_bf16(res.p, attn_gamma, norm.p, normb.p, h, c.hc, m, float(cp.epsilon), nullptr);
        mix_device(cp, prefix + "hc_attn_", norm.p, m, mixed.p, inject.p, normb.p, hc_rs ? res.p : nullptr, hc_rs ? rs->p : nullptr, hc_rs ? attn_gamma : nullptr);
        Device<float> k(size_t(m) * row), v(size_t(m) * row), kn(size_t(m) * row);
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
        ck(cudaMemcpyAsync(a.k->p + size_t(a.len) * row, kb.p, kb.count * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, nullptr));
        ck(cudaMemcpyAsync(a.v->p + size_t(a.len) * row, vb.p, vb.count * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, nullptr));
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
    std::vector<float> embedding;
    if (!emb) { std::vector<uint64_t> rows(tokens.begin(), tokens.end()); embedding = cp.file("token_embd.weight").gather_rows("token_embd.weight", rows); }
    const size_t emb_count = size_t(n) * size_t(h);
    std::unique_ptr<Device<float>> residual;
    { PersistentAlloc keep; residual = std::make_unique<Device<float>>(size_t(n) * width); }
    {
        ArenaMark scratch;
        Device<float> de(emb_count), en(emb_count), hn(size_t(n) * width), cat(size_t(n) * c.hc * 2 * h);
        if (emb) ck(cudaMemcpy(de.p, emb, emb_count * sizeof(float), cudaMemcpyHostToDevice)); else de.put(embedding);
        tqllm_cuda::hc_norm(de.p, cp.dense_device(nx + "enorm.weight"), en.p, h, 1, n, float(cp.epsilon), nullptr);
        tqllm_cuda::hc_norm(h_rows, cp.dense_device(nx + "hnorm.weight"), hn.p, h, c.hc, n, float(cp.epsilon), nullptr);
        for (int sidx = 0; sidx < c.hc; ++sidx)
            ck(cudaMemcpy2DAsync(cat.p + size_t(sidx) * 2 * h, size_t(c.hc) * 2 * h * sizeof(float), en.p, size_t(h) * sizeof(float),
                                 size_t(h) * sizeof(float), size_t(n), cudaMemcpyDeviceToDevice, nullptr));
        ck(cudaMemcpy2DAsync(cat.p + h, size_t(2) * h * sizeof(float), hn.p, size_t(h) * sizeof(float), size_t(h) * sizeof(float),
                             size_t(n) * c.hc, cudaMemcpyDeviceToDevice, nullptr));
        cp.project(nx + "eh_proj.weight", cat.p, residual->p, 2 * h, h, n * c.hc);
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
    Device<float> hcopy{size_t(width)};
    ck(cudaMemcpyAsync(hcopy.p, mtp_h->p, size_t(width) * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
    const int d = mtp_batch({token}, hcopy.p);
    mtp_att.len -= 1;
    return d;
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
        Device<float> de(embedding.size()), en(embedding.size()), hn(size_t(N) * width), cat(size_t(N) * c.hc * 2 * h); de.put(embedding);
        tqllm_cuda::hc_norm(de.p, cp.dense_device(nx + "enorm.weight"), en.p, h, 1, N, float(cp.epsilon), nullptr);
        for (size_t i = g0; i < g1; ++i) {
            const auto & sg = segs[i - g0];
            tqllm_cuda::hc_norm(hs[i], cp.dense_device(nx + "hnorm.weight"), hn.p + size_t(sg.off) * width, h, c.hc, sg.n, float(cp.epsilon), nullptr);
        }
        for (int sidx = 0; sidx < c.hc; ++sidx)
            ck(cudaMemcpy2DAsync(cat.p + size_t(sidx) * 2 * h, size_t(c.hc) * 2 * h * sizeof(float), en.p, size_t(h) * sizeof(float),
                                 size_t(h) * sizeof(float), size_t(N), cudaMemcpyDeviceToDevice, nullptr));
        ck(cudaMemcpy2DAsync(cat.p + h, size_t(2) * h * sizeof(float), hn.p, size_t(h) * sizeof(float), size_t(h) * sizeof(float),
                             size_t(N) * c.hc, cudaMemcpyDeviceToDevice, nullptr));
        auto residual = std::make_unique<Device<float>>(size_t(N) * width);
        cp.project(nx + "eh_proj.weight", cat.p, residual->p, 2 * h, h, N * c.hc);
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

std::vector<int> DecodeModel::mtp_drafts(int d1, int count) {
    if (count <= 0) return {};  // drafts=0: plain decode (the length fix-up below assumes at least one draft)
    std::vector<int> d{d1};
    Device<float> hcopy{size_t(width)};
    // cp.run.draft_tau = t: stop drafting once the last draft's top probability is below t (at least one draft). The verify
    // output does not depend on the block length (greedy text identical for drafts 2-5), so the text is unchanged.
    const float tau = cp.run.draft_tau;
    for (int i = 1; i < count && tqllm::flashnext::keep_drafting(tau, draft_conf); ++i) {
        ck(cudaMemcpyAsync(hcopy.p, mtp_h->p, size_t(width) * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        ple_queue(d.back());  // a block token: its PLE rows are gathered while this draft runs
        d.push_back(mtp_batch({d.back()}, hcopy.p));
    }
    mtp_att.len -= int(d.size()) - 1;
    return d;
}
