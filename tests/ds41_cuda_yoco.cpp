// DeepSeek-V4.1 YOCO exact causal-cone prefill parity tests:
// - Variant A (compress_ratio=1 at cut_layer=2, matching DS41-40L) & Variant B (compress_ratio=2 at cut_layer=2
//   with odd prompt length so out_start[cut] is odd, exercising odd-token compress_into splitting & relay telescoping)
// - prefill_layer_major_window (multi-window with fully-pruned Window 0, straddling Window 1, tail Window 2)
// - prefill_layer_major_super: VRAM-resident (compact, FP32, prefill_int8=1) AND VramBudget-forced host-staged
//   pipe_ready (!h_in_vram, !topk_in_vram, layer_dq, n_full_subs >= 2)
// - 2-rank in-process splits at cut=2 (cut == cut_layer), cut=3 (cut_layer + 1), & cut=4 (mid-YOCO), verifying
//   relay_ckv_only + partial relay_buffers match 1-GPU on both window and super prefill
// - prefill_state() (do_sample=false) + step() parity
// - Multi-turn prefix reuse + mid-gap SWA rewind safety (`swa_retained_from` + `save_swa_point` fallback) on
//   both non-wrapping (`ring_rows == capacity`) and wrapping (`ring_rows < capacity`) SWA rings
// - DSpark context taps + ingest_context + draft() parity with YOCO active (both cut_ratio=1 & 2, prompt > ring_cap,
//   window + super-prefill, 1-GPU & 2-rank split)
// Part of test-ds41-cuda-parity.
#include "device_caps.hpp"
#include "device_free_cuda.hpp"
#include "ds41_config.hpp"
#include "ds41_cuda_impl.hpp"
#include "ds41_dspark.hpp"
#include "gguf.hpp"
#include "hf_test_util.hpp"
#include "lockstep.hpp"
#include "prefill_observer.hpp"
#include "tp_comm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace tqllm;

std::string ds41_test_write_synth_dspark(const std::string &dir, const Ds41Config &cfg);

namespace {
int g_yoco_failures = 0;
void check(bool ok, const std::string &what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++g_yoco_failures;
    }
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size() || a.empty()) return std::numeric_limits<float>::infinity();
    float md = 0.f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<float>::infinity();
        md = std::max(md, std::fabs(a[i] - b[i]));
    }
    return md;
}

struct YocoTpChannel final : ByteChannel {
    explicit YocoTpChannel(std::shared_ptr<TpComm> t) : tp(std::move(t)) {}
    void send(const void *p, size_t n) override { tp->ctl_send(p, n); }
    void recv(void *p, size_t n) override { tp->ctl_recv(p, n); }
    bool alive() const noexcept override { return tp->alive(); }
    void shutdown() noexcept override { tp->shutdown(); }
    std::shared_ptr<TpComm> tp;
};

struct DirCleanup {
    std::filesystem::path dir;
    ~DirCleanup() {
        std::error_code ec;
        if (!dir.empty()) std::filesystem::remove_all(dir, ec);
    }
};

struct SuperDiag {
    bool used_super = false;
    bool h_in_vram = false;
    bool topk_in_vram = false;
    bool pipe_ready = false;
    bool layer_dq = false;
    bool use_down_b = false;
};

// 6-layer EXL3 fixture with kv_sources=[0, 2], index_sources=[0, 2, 4], cand_src=2, engram=[1] (< cut=2),
// configurable sliding_window, hidden_size, n_experts_used, and cut_ratio (1 or 2) on layer 2.
std::string write_yoco_exl3_fixture(const std::string &parent_dir, const char *tag, int cut_ratio,
                                    uint64_t swa_w = 8, uint64_t H = 128, uint64_t K = 2) {
    namespace fs = std::filesystem;
    using ST = tqllm_test::SafetensorEntry;
    const fs::path dir = fs::path(parent_dir) / tag;
    fs::remove_all(dir);
    fs::create_directories(dir);

    constexpr uint64_t L = 6, F = 128, V = 128, qr = 128;
    constexpr uint64_t og = 2, orank = 128, hc = 4, edim = 32;
    constexpr uint64_t nh = 8, D = 32, rd = 8, ih = 4, idim = 32;
    const uint64_t E = std::max<uint64_t>(4, K);
    constexpr uint64_t idx_topk = 8, cblk = 4, max_pos = 32768;
    const std::string ratios = (cut_ratio == 1) ? "[2,0,1,0,1,1]" : "[2,0,2,0,2,2]";
    {
        std::ofstream(dir / "config.json")
            << R"({"architectures":["DeepseekV41ForCausalLM"],"vocab_size":)" << V
            << R"(,"hidden_size":)" << H << R"(,"num_hidden_layers":)" << L
            << R"(,"num_attention_heads":)" << nh << R"(,"head_dim":)" << D
            << R"(,"qk_rope_head_dim":)" << rd << R"(,"q_lora_rank":)" << qr
            << R"(,"o_groups":)" << og << R"(,"o_lora_rank":)" << orank
            << R"(,"sliding_window":)" << swa_w << R"(,"max_position_embeddings":)" << max_pos
            << R"(,"rope_theta":10000,"compress_rope_theta":100000,"rms_norm_eps":1e-6)"
            << R"(,"hc_mult":)" << hc << R"(,"hc_sinkhorn_iters":10,"hc_eps":1e-6)"
            << R"(,"n_routed_experts":)" << E << R"(,"num_experts_per_tok":)" << K << R"(,"n_shared_experts":1)"
            << R"(,"moe_intermediate_size":)" << F << R"(,"routed_scaling_factor":1.0,"norm_topk_prob":true,"swiglu_limit":10.0)"
            << R"(,"index_n_heads":)" << ih << R"(,"index_head_dim":)" << idim
            << R"(,"index_topk":)" << idx_topk << R"(,"candidate_block_size":)" << cblk
            << R"(,"candidate_topk_blocks":8,"candidate_source_layer_id":2)"
            << R"(,"compress_ratios":)" << ratios
            << R"(,"kv_source_layer_ids":[0,2],"index_source_layer_ids":[0,2,4],"engram_layer_ids":[1])"
            << R"(,"engram_max_ngram_size":3,"engram_n_heads":2,"engram_head_dim":)" << edim
            << R"(,"engram_pad_token_id":2,"engram_vocab_size":16,"bos_token_id":0,"eos_token_id":1,"pad_token_id":2})";
        std::string vocab = R"({"a":3,"b":4)";
        for (uint64_t i = 5; i < V; ++i) vocab += ",\"t" + std::to_string(i) + "\":" + std::to_string(i);
        vocab += "}";
        std::ofstream(dir / "tokenizer.json") << R"({"model":{"vocab":)" << vocab
            << R"(,"merges":["a b"]},"added_tokens":[{"id":0,"content":"<bos>","special":true},{"id":1,"content":"<eos>","special":true},{"id":2,"content":"<pad>","special":true}]})";
        std::ofstream(dir / "tokenizer_config.json") << R"({"bos_token":"<bos>","eos_token":"<eos>","pad_token":"<pad>"})";
    }
    std::map<std::string, ST> ts;
    ts["embed.weight"] = {"BF16", {V, H}, tqllm_test::bf16_rand_bytes(V * H, 101, 0.25f)};
    ts["norm.weight"] = {"BF16", {H}, tqllm_test::bf16_rand_bytes(H, 102, 0.05f, 1.0f)};
    tqllm_test::add_rand_trellis(ts, "head", H, V, 103);
    for (uint64_t l = 0; l < L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        const uint32_t s0 = uint32_t(200 + l * 100);
        ts[p + "attn_norm.weight"] = {"BF16", {H}, tqllm_test::bf16_rand_bytes(H, s0 + 1, 0.05f, 1.0f)};
        ts[p + "ffn_norm.weight"] = {"BF16", {H}, tqllm_test::bf16_rand_bytes(H, s0 + 2, 0.05f, 1.0f)};
        tqllm_test::add_rand_trellis(ts, p + "attn.wq_a", H, qr, s0 + 3);
        ts[p + "attn.q_norm.weight"] = {"BF16", {qr}, tqllm_test::bf16_rand_bytes(qr, s0 + 4, 0.05f, 1.0f)};
        tqllm_test::add_rand_trellis(ts, p + "attn.wq_b", qr, nh * D, s0 + 5);
        ts[p + "attn.wkv.weight"] = {"F16", {D, H}, tqllm_test::f16_rand_bytes(D * H, s0 + 6, 0.1f)};
        ts[p + "attn.kv_norm.weight"] = {"BF16", {D}, tqllm_test::bf16_rand_bytes(D, s0 + 7, 0.05f, 1.0f)};
        ts[p + "attn.attn_sink"] = {"F32", {nh}, tqllm_test::f32_rand_bytes(nh, s0 + 8, 0.1f)};
        for (uint64_t gr = 0; gr < og; ++gr)
            tqllm_test::add_rand_trellis(ts, p + "attn.wo_a.slice." + std::to_string(gr), (nh * D) / og, orank,
                                         s0 + 10 + uint32_t(gr));
        tqllm_test::add_rand_trellis(ts, p + "attn.wo_b", og * orank, H, s0 + 15);
        for (const char *k : {"attn", "ffn"}) {
            const uint64_t mix = (2 + hc) * hc;
            const uint32_t ks = s0 + (std::string(k) == "attn" ? 20u : 25u);
            ts[p + "hc_" + k + "_fn"] = {"F32", {mix, hc * H}, tqllm_test::f32_rand_bytes(mix * hc * H, ks, 0.02f)};
            ts[p + "hc_" + k + "_base"] = {"F32", {mix}, tqllm_test::f32_rand_bytes(mix, ks + 1, 0.05f)};
            ts[p + "hc_" + k + "_scale"] = {"F32", {3}, tqllm_test::f32_rand_bytes(3, ks + 2, 0.02f, 0.1f)};
        }
        if (l == 0 || l == 2) {
            ts[p + "attn.compressor.wkv.weight"] = {"F16", {D, H}, tqllm_test::f16_rand_bytes(D * H, s0 + 30, 0.1f)};
            ts[p + "attn.compressor.norm.weight"] = {"BF16", {D}, tqllm_test::bf16_rand_bytes(D, s0 + 31, 0.05f, 1.0f)};
            if (l == 0 || cut_ratio == 2)
                ts[p + "attn.compressor.wgate.weight"] = {"F16", {D, H}, tqllm_test::f16_rand_bytes(D * H, s0 + 32, 0.1f)};
            ts[p + "attn.indexer.wk.weight"] = {"F16", {idim, D}, tqllm_test::f16_rand_bytes(idim * D, s0 + 33, 0.1f)};
            ts[p + "attn.indexer.k_norm.weight"] = {"BF16", {idim}, tqllm_test::bf16_rand_bytes(idim, s0 + 34, 0.05f, 1.0f)};
        }
        if (l == 0 || l == 2 || l == 4) {
            tqllm_test::add_rand_trellis(ts, p + "attn.indexer.wq_b", qr, ih * idim, s0 + 35);
            ts[p + "attn.indexer.weights_proj.weight"] = {"F16", {ih, H}, tqllm_test::f16_rand_bytes(ih * H, s0 + 36, 0.1f)};
        }
        if (l == 1) {
            ts[p + "engram.wkv.weight"] = {"F16", {H * (hc + 1), 4 * edim},
                                           tqllm_test::f16_rand_bytes(H * (hc + 1) * 4 * edim, s0 + 40, 0.08f)};
            ts[p + "engram.k_weight"] = {"F32", {hc, H}, tqllm_test::f32_rand_bytes(hc * H, s0 + 41, 0.2f)};
            ts[p + "engram.q_weight"] = {"F32", {hc, H}, tqllm_test::f32_rand_bytes(hc * H, s0 + 42, 0.2f)};
        }
        ts[p + "ffn.gate.weight"] = {"F16", {E, H}, tqllm_test::f16_rand_bytes(E * H, s0 + 50, 0.15f)};
        ts[p + "ffn.gate.bias"] = {"F32", {E}, tqllm_test::f32_rand_bytes(E, s0 + 51, 0.05f)};
        tqllm_test::add_rand_trellis(ts, p + "ffn.shared_experts.w1", H, F, s0 + 52);
        tqllm_test::add_rand_trellis(ts, p + "ffn.shared_experts.w3", H, F, s0 + 53);
        tqllm_test::add_rand_trellis(ts, p + "ffn.shared_experts.w2", F, H, s0 + 54);
        for (uint64_t e = 0; e < E; ++e) {
            const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
            tqllm_test::add_rand_trellis(ts, ep + "w1", H, F, s0 + 60 + uint32_t(e * 3));
            tqllm_test::add_rand_trellis(ts, ep + "w3", H, F, s0 + 61 + uint32_t(e * 3));
            tqllm_test::add_rand_trellis(ts, ep + "w2", F, H, s0 + 62 + uint32_t(e * 3));
        }
    }
    tqllm_test::write_safetensors(dir / "model.safetensors", ts);

    const uint64_t erows = 17 + 19 + 23 + 29;
    std::mt19937 erng(9001);
    std::uniform_int_distribution<int> e4(0, 120);
    std::vector<char> eq(erows * edim), es(erows * (edim / 32), char(125));
    for (char &c : eq) c = char(uint8_t(e4(erng)));
    std::map<std::string, ST> ets;
    ets["layers.1.engram.embed.weight"] = {"F8_E4M3", {erows, edim}, std::move(eq)};
    ets["layers.1.engram.embed.scale"] = {"U8", {erows, edim / 32}, std::move(es)};
    tqllm_test::write_safetensors(dir / "ngram_embedding.safetensors", ets);
    return dir.string();
}

SuperDiag read_super_diag(const Ds41Cuda &ds, int pf_win) {
    SuperDiag d{};
    if (ds.super_pf_work && ds.super_pf_work->super_cap > pf_win) {
        d.used_super = true;
        d.h_in_vram = ds.super_pf_work->h_in_vram;
        d.topk_in_vram = ds.super_pf_work->topk_in_vram;
        d.pipe_ready = ds.super_pf_work->pipe_ready;
        d.layer_dq = ds.super_pf_work->layer_dq != nullptr;
        d.use_down_b = ds.super_pf_work->use_down_b;
    }
    return d;
}

// Compute a process-wide VramBudget ceiling that leaves `desired_free` bytes visible to `prepare_super_prefill`,
// placing `avail_extra_vram` strictly between `dev_stream + pipe_dev_ask + layer_dq + slack` and
// `min(dev_exact, dev_stream + vram_state) + slack` so super-prefill organically selects host-staged `pipe_ready`.
size_t host_staged_pipe_budget(const Ds41Cuda &ds, int win_cap, int super_cap, int total) {
    const int cand_stride = ds.request_cand_stride(size_t(total));
    const int alloc_cand = ds41_alloc_candidate_stride(ds.block_stride, cand_stride);
    const size_t base_work = ds.work_bytes_for(win_cap, alloc_cand);
    size_t unbuilt = 0, max_temp = 0;
    for (size_t l = 0; l < ds.local.size(); ++l) {
        if (!ds.layer_slot_bytes[l] || !ds.layer_planned_slots[l]) continue;
        const size_t pb = ds.layer_slot_bytes[l] * size_t(ds.layer_planned_slots[l]) + kExpertBankMaxPadding;
        if (!ds.bank->bank_ready(int(l))) unbuilt += pb;
        const int ts = std::min(ds.layer_planned_slots[l], ds.temp_bank_slots());
        max_temp = std::max(max_temp, ds.layer_slot_bytes[l] * size_t(ts) + kExpertBankMaxPadding);
    }
    const Ds41SuperPrefillShape shape{ds.cfg.hidden, ds.cfg.hc_mult, ds.cfg.n_experts_used, ds.cfg.indexer_top_k,
                                      cand_stride, true, true};
    const size_t dev_stream = ds41_super_prefill_dev_bytes(shape, super_cap, false);
    const size_t dev_exact = ds41_super_prefill_dev_bytes(shape, super_cap, true);
    const size_t vram_state = ds41_super_vram_state_bytes(shape, super_cap, false);
    const size_t pipe_ask =
        2u * ds41_align256(size_t(win_cap) * size_t(ds.cfg.hc_mult) * size_t(ds.cfg.hidden) * sizeof(__nv_bfloat16));
    const size_t lo_need = dev_stream + pipe_ask + (size_t(2) << 20) + kDs41AllocSlack;
    const size_t hi_cap = std::min(dev_exact, dev_stream + vram_state) + kDs41AllocSlack;
    const size_t target_avail = lo_need < hi_cap ? (lo_need + (hi_cap - lo_need) / 2u) : lo_need;
    const size_t desired_free = unbuilt + base_work + max_temp + kDs41BorrowSpare + target_avail;
    return process_vram_bytes() + desired_free;
}

std::vector<uint32_t> run_single_yoco(const GgufFile &g, const Ds41Config &cfg, uint32_t ctx,
                                      const std::vector<uint32_t> &prompt, int pf_win, int gen_toks,
                                      bool ref_quant, std::vector<float> &lg_out,
                                      const std::string &dspark_path = "", int drafts = -1,
                                      uint32_t *out_swa_retained = nullptr, SuperDiag *out_diag = nullptr,
                                      int prefill_int8 = 0, bool force_host_pipe = false) {
    auto eng = make_ds41_engine(g, cfg, ctx, {0, uint32_t(cfg.n_layer)}, {}, 0, /*reference_quant=*/ref_quant,
                                0, nullptr, /*prompt_reuse=*/false, 0, dspark_path, false, prefill_int8);
    eng->set_ignore_eos(true);
    ds41_set_prefill_window(*eng, pf_win);
    auto &ds = static_cast<Ds41Cuda &>(*eng);
    const size_t budget_bytes =
        force_host_pipe ? host_staged_pipe_budget(ds, pf_win, int(prompt.size()), int(prompt.size())) : 0u;
    VramBudget budget(budget_bytes);
    eng->chunked_prefill()->spec_prefill_begin(prompt, uint32_t(gen_toks), drafts);
    if (out_diag) *out_diag = read_super_diag(ds, pf_win);
    while (eng->chunked_prefill()->spec_prefill_step()) {}
    check(eng->first_logits(lg_out), "yoco single: first_logits ready");
    if (out_swa_retained) *out_swa_retained = ds.swa_retained_from;
    while (eng->spec_advance()) {}
    return eng->spec_finish(nullptr);
}

std::vector<uint32_t> run_split_yoco(const GgufFile &g, const Ds41Config &cfg, uint32_t ctx, uint32_t cut,
                                     const std::vector<uint32_t> &prompt, int pf_win, int gen_toks,
                                     bool ref_quant, std::vector<float> &lg_out,
                                     const std::string &dspark_path = "", int drafts = -1,
                                     SuperDiag *out_diag = nullptr, int prefill_int8 = 0,
                                     bool force_host_pipe = false) {
    auto comms = TpComm::make_inproc({0, 0});
    const std::array<LayerRange, 2> ranges{{{0, cut}, {cut, uint32_t(cfg.n_layer)}}};
    std::exception_ptr r1_err;
    std::mutex init_mu;
    std::condition_variable init_cv;
    bool r1_ready = false;

    std::thread th1([&] {
        std::unique_ptr<LockstepEngine> r1;
        try {
            auto inner = make_ds41_engine(g, cfg, ctx, ranges[1], comms[1], 0, /*reference_quant=*/ref_quant,
                                          0, nullptr, false, 0, dspark_path, false, prefill_int8);
            ds41_set_prefill_window(*inner, pf_win);
            r1 = std::make_unique<LockstepEngine>(std::move(inner), std::make_shared<YocoTpChannel>(comms[1]), 1);
            {
                std::lock_guard<std::mutex> lk(init_mu);
                r1_ready = true;
                init_cv.notify_all();
            }
        } catch (...) {
            comms[1]->shutdown();
            {
                std::lock_guard<std::mutex> lk(init_mu);
                r1_err = std::current_exception();
                r1_ready = true;
                init_cv.notify_all();
            }
            return;
        }
        try {
            r1->follow();
        } catch (...) {
            comms[1]->shutdown();
        }
        r1.reset();
    });
    struct JoinGuard {
        std::shared_ptr<TpComm> comm0;
        std::thread *th = nullptr;
        bool stopped = false;
        ~JoinGuard() {
            if (!stopped && comm0) comm0->shutdown();
            if (th && th->joinable()) th->join();
        }
    } guard{comms[0], &th1};

    auto inner0 = make_ds41_engine(g, cfg, ctx, ranges[0], comms[0], 0, /*reference_quant=*/ref_quant,
                                   0, nullptr, false, 0, dspark_path, false, prefill_int8);
    ds41_set_prefill_window(*inner0, pf_win);
    auto *raw0 = static_cast<Ds41Cuda *>(inner0.get());
    auto r0 = std::make_unique<LockstepEngine>(std::move(inner0), std::make_shared<YocoTpChannel>(comms[0]), 0);
    {
        std::unique_lock<std::mutex> lk(init_mu);
        init_cv.wait(lk, [&] { return r1_ready; });
    }
    if (r1_err) {
        r0.reset();
        std::rethrow_exception(r1_err);
    }
    r0->set_ignore_eos(true);
    const size_t budget_bytes =
        force_host_pipe ? host_staged_pipe_budget(*raw0, pf_win, int(prompt.size()), int(prompt.size())) : 0u;
    VramBudget budget(budget_bytes);
    SuperDiag saw{};
    {
        PrefillCancellation probe([&] {
            if (!saw.used_super) saw = read_super_diag(*raw0, pf_win);
            return false;
        });
        r0->spec_begin(prompt, uint32_t(gen_toks), drafts);
    }
    if (out_diag) *out_diag = saw;
    check(r0->first_logits(lg_out), "yoco split: first_logits ready");
    while (r0->spec_advance()) {}
    const auto toks = r0->spec_finish(nullptr);
    r0->stop_followers();
    guard.stopped = true;
    r0.reset();
    return toks;
}

void run_yoco_variant(const std::string &parent_dir, int cut_ratio) {
    const std::string tag = cut_ratio == 1 ? "synth-ds41-yoco-r1" : "synth-ds41-yoco-r2";
    const std::string dir = write_yoco_exl3_fixture(parent_dir, tag.c_str(), cut_ratio);
    DirCleanup cleanup{dir};
    const GgufFile g = gguf_open(dir);
    const Ds41Config cfg = ds41_parse_config(g);
    ds41_validate_schema(g, cfg);
    const uint32_t V = uint32_t(cfg.vocab);

    // Odd prompt length (259) exercises odd-token compress_into splitting & odd-boundary relay_ckv_only when cut_ratio=2.
    std::vector<uint32_t> p_win(259);
    for (size_t i = 0; i < p_win.size(); ++i) p_win[i] = uint32_t((i * 11u + (i / 13u) * 5u + 3u) % V);

    // 1) Multi-window YOCO (pf_window=128: Window 0 fully pruned above cut=2, Window 1 straddles, Window 2 tail)
    //    vs non-YOCO chunked prefill (pf_window=0) + 2-rank splits at cut=2 (cut_layer), cut=3, and cut=4.
    std::vector<float> lg_chunk, lg_win, lg_sp2, lg_sp3, lg_sp4;
    const auto tok_chunk = run_single_yoco(g, cfg, 512, p_win, /*pf_win=*/0, 6, true, lg_chunk);
    uint32_t swa_ret = 0;
    const auto tok_win = run_single_yoco(g, cfg, 512, p_win, /*pf_win=*/128, 6, true, lg_win, "", -1, &swa_ret);
    const int exp_swa_save = Ds41SwaPoints::rows(cfg.sliding_window, 2);
    const auto plan_259 = ds41_plan_yoco_prefill(cfg.n_layer, cfg.kv_src_of, cfg.engram_layers, cfg.sliding_window,
                                                  int(p_win.size()), exp_swa_save, 0, true);
    check(plan_259.active() && plan_259.cut_layer == 2, tag + ": YOCO plan active with cut_layer=2");
    check(swa_ret == uint32_t(plan_259.start_kv(cfg.n_layer - 1)),
          tag + ": swa_retained_from matches yoco.start_kv(n_layer - 1) (" + std::to_string(swa_ret) + " vs " +
              std::to_string(plan_259.start_kv(cfg.n_layer - 1)) + ")");
    const float d_win = max_abs_diff(lg_chunk, lg_win);
    check(d_win < 0.05f && tok_win == tok_chunk,
          tag + ": multi-window YOCO matches non-YOCO chunked baseline (max_abs=" + std::to_string(d_win) + ")");

    const auto tok_sp2 = run_split_yoco(g, cfg, 512, 2, p_win, /*pf_win=*/128, 6, true, lg_sp2);
    const auto tok_sp3 = run_split_yoco(g, cfg, 512, 3, p_win, /*pf_win=*/128, 6, true, lg_sp3);
    const auto tok_sp4 = run_split_yoco(g, cfg, 512, 4, p_win, /*pf_win=*/128, 6, true, lg_sp4);
    const float d_sp2 = max_abs_diff(lg_win, lg_sp2);
    const float d_sp3 = max_abs_diff(lg_win, lg_sp3), d_sp4 = max_abs_diff(lg_win, lg_sp4);
    check(d_sp2 < 1e-4f && tok_sp2 == tok_win,
          tag + ": 2-rank split (cut=2==cut_layer) window YOCO matches 1-GPU (max_abs=" + std::to_string(d_sp2) + ")");
    check(d_sp3 < 1e-4f && tok_sp3 == tok_win,
          tag + ": 2-rank split (cut=3) window YOCO matches 1-GPU (max_abs=" + std::to_string(d_sp3) + ")");
    check(d_sp4 < 1e-4f && tok_sp4 == tok_win,
          tag + ": 2-rank split (cut=4) window YOCO matches 1-GPU (max_abs=" + std::to_string(d_sp4) + ")");

    // 1b) prefill_state() (do_sample=false) + step() parity against cold prefill.
    {
        auto st_eng = make_ds41_engine(g, cfg, 512, {0, uint32_t(cfg.n_layer)}, {}, 0, /*reference_quant=*/true,
                                       0, nullptr, false, 0, "", false, 0);
        ds41_set_prefill_window(*st_eng, 128);
        std::vector<uint32_t> prefix(p_win.begin(), p_win.end() - 1);
        check(st_eng->prefill_state(prefix, 0), tag + ": prefill_state() succeeded with YOCO");
        const uint32_t t0 = st_eng->step(p_win.back(), uint32_t(prefix.size()), true, nullptr);
        std::vector<float> lg_st(V, 0.f);
        auto &st_ds = static_cast<Ds41Cuda &>(*st_eng);
        check(cudaMemcpy(lg_st.data(), st_ds.scores, size_t(V) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
              tag + ": reading step() logits after prefill_state()");
        const float d_st = max_abs_diff(lg_win, lg_st);
        check(d_st < 0.05f && t0 == tok_win[0],
              tag + ": prefill_state() + step() matches window YOCO (max_abs=" + std::to_string(d_st) + ")");
    }

    // 2) Super-prefill YOCO (total=4611, pf_window=4096 -> M=2 sub-windows) on 1-GPU (compact, FP32, INT8)
    //    and 2-rank splits (cut=2, cut=3, cut=4), compared against pf_window=2048 window baseline.
    std::vector<uint32_t> p_sup(4611);
    for (size_t i = 0; i < p_sup.size(); ++i) p_sup[i] = uint32_t((i * 7u + (i / 17u) * 9u + 3u) % V);
    std::vector<float> lg_sref, lg_sup, lg_sref_f32, lg_sup_f32, lg_ssp2, lg_ssp3, lg_ssp4;
    const auto tok_sref = run_single_yoco(g, cfg, 5120, p_sup, /*pf_win=*/2048, 6, true, lg_sref);
    SuperDiag diag_sup{}, diag_sup_f32{}, diag_ssp2{}, diag_ssp3{}, diag_ssp4{};
    const auto tok_sup = run_single_yoco(g, cfg, 5120, p_sup, /*pf_win=*/4096, 6, true, lg_sup, "", -1, nullptr, &diag_sup);
    const auto tok_sref_f32 = run_single_yoco(g, cfg, 5120, p_sup, /*pf_win=*/2048, 6, false, lg_sref_f32);
    const auto tok_sup_f32 = run_single_yoco(g, cfg, 5120, p_sup, /*pf_win=*/4096, 6, false, lg_sup_f32, "", -1, nullptr, &diag_sup_f32);
    const auto tok_ssp2 = run_split_yoco(g, cfg, 5120, 2, p_sup, /*pf_win=*/4096, 6, true, lg_ssp2, "", -1, &diag_ssp2);
    const auto tok_ssp3 = run_split_yoco(g, cfg, 5120, 3, p_sup, /*pf_win=*/4096, 6, true, lg_ssp3, "", -1, &diag_ssp3);
    const auto tok_ssp4 = run_split_yoco(g, cfg, 5120, 4, p_sup, /*pf_win=*/4096, 6, true, lg_ssp4, "", -1, &diag_ssp4);
    check(diag_sup.used_super && diag_sup_f32.used_super && diag_ssp2.used_super &&
          diag_ssp3.used_super && diag_ssp4.used_super,
          tag + ": super-prefill activated on 1-GPU compact, 1-GPU FP32, and 2-rank splits (cut=2,3,4)");
    const float d_sup = max_abs_diff(lg_sref, lg_sup);
    const float d_sup_f32 = max_abs_diff(lg_sref_f32, lg_sup_f32);
    const float d_ssp2 = max_abs_diff(lg_sup, lg_ssp2);
    const float d_ssp3 = max_abs_diff(lg_sup, lg_ssp3);
    const float d_ssp4 = max_abs_diff(lg_sup, lg_ssp4);
    check(d_sup < 0.05f && tok_sup == tok_sref,
          tag + ": 1-GPU super-prefill YOCO (compact) matches window ref (max_abs=" + std::to_string(d_sup) + ")");
    check(d_sup_f32 < 0.05f && tok_sup_f32 == tok_sref_f32,
          tag + ": 1-GPU super-prefill YOCO (FP32) matches window ref (max_abs=" + std::to_string(d_sup_f32) + ")");
    check(d_ssp2 < 1e-4f && tok_ssp2 == tok_sup,
          tag + ": 2-rank split (cut=2) super-prefill YOCO matches 1-GPU (max_abs=" + std::to_string(d_ssp2) + ")");
    check(d_ssp3 < 1e-4f && tok_ssp3 == tok_sup,
          tag + ": 2-rank split (cut=3) super-prefill YOCO matches 1-GPU (max_abs=" + std::to_string(d_ssp3) + ")");
    check(d_ssp4 < 1e-4f && tok_ssp4 == tok_sup,
          tag + ": 2-rank split (cut=4) super-prefill YOCO matches 1-GPU (max_abs=" + std::to_string(d_ssp4) + ")");

    if (device_caps(0).cc >= 80 && cut_ratio == 1) {
        std::vector<float> lg_i8_ref, lg_i8_sup;
        SuperDiag diag_i8{};
        const auto tok_i8_ref = run_single_yoco(g, cfg, 5120, p_sup, /*pf_win=*/2048, 4, true, lg_i8_ref, "", -1,
                                                nullptr, nullptr, /*prefill_int8=*/1);
        const auto tok_i8_sup = run_single_yoco(g, cfg, 5120, p_sup, /*pf_win=*/4096, 4, true, lg_i8_sup, "", -1,
                                                nullptr, &diag_i8, /*prefill_int8=*/1);
        const float d_i8 = max_abs_diff(lg_i8_ref, lg_i8_sup);
        check(diag_i8.used_super && d_i8 < 0.05f && tok_i8_sup == tok_i8_ref,
              tag + ": INT8 dense prefill + YOCO super-prefill matches INT8 window ref (max_abs=" +
                  std::to_string(d_i8) + ")");
    }

    // 3) Multi-turn prefix reuse + mid-gap SWA rewind safety on BOTH non-wrapping (ctx=640, ring_rows==capacity)
    //    and wrapping (ctx=1280, ring_rows < capacity) SWA rings:
    //    Turn 1 (256) -> Turn 2a (+40 append, resumes at 256) -> Turn 2b (+200 long append from 256, creating
    //    a pruned SWA gap [256, 456 - swa_save)) -> Turn 3 (edit at 310 inside pruned gap: must fall back to
    //    Turn 1's save point at exact 256 and match fresh cold prefill!).
    for (uint32_t reuse_ctx : {640u, 1280u}) {
        const std::string rtag = tag + " ctx=" + std::to_string(reuse_ctx);
        std::vector<uint32_t> p1(256);
        for (size_t i = 0; i < p1.size(); ++i) p1[i] = uint32_t((i * 5u + (i / 11u) * 3u + 3u) % V);
        std::vector<uint32_t> p2a = p1;
        for (int i = 0; i < 40; ++i) p2a.push_back(uint32_t((i * 9u + 7u) % V));
        std::vector<uint32_t> p2b = p1;
        for (int i = 0; i < 200; ++i) p2b.push_back(uint32_t((i * 13u + 11u) % V));
        std::vector<uint32_t> p3(p2b.begin(), p2b.begin() + 310);
        for (int i = 0; i < 20; ++i) p3.push_back(uint32_t((i * 17u + 19u) % V));

        std::vector<float> cold_2a, cold_2b, cold_3;
        const auto ctok_2a = run_single_yoco(g, cfg, reuse_ctx, p2a, 256, 4, true, cold_2a);
        const auto ctok_2b = run_single_yoco(g, cfg, reuse_ctx, p2b, 256, 4, true, cold_2b);
        const auto ctok_3 = run_single_yoco(g, cfg, reuse_ctx, p3, 256, 4, true, cold_3);

        auto reuse = make_ds41_engine(g, cfg, reuse_ctx, {0, uint32_t(cfg.n_layer)}, {}, 0, /*reference_quant=*/true,
                                      0, nullptr, /*prompt_reuse=*/true, 0, "", false, /*prefill_int8=*/0);
        reuse->set_ignore_eos(true);
        ds41_set_prefill_window(*reuse, 256);
        auto &rds = static_cast<Ds41Cuda &>(*reuse);
        check(!rds.swa_point_rows.empty(), rtag + ": swa_point_rows allocated for YOCO rewind");
        auto run_turn = [&](const std::vector<uint32_t> &pr, std::vector<float> &lg, uint32_t &res_pos) {
            reuse->chunked_prefill()->spec_prefill_begin(pr, 4, -1);
            res_pos = uint32_t(rds.pf_session.cur.begin);
            while (reuse->chunked_prefill()->spec_prefill_step()) {}
            check(reuse->first_logits(lg), rtag + ": reuse turn first_logits ready");
            while (reuse->spec_advance()) {}
            return reuse->spec_finish(nullptr);
        };
        std::vector<float> rlg_1, rlg_2a, rlg_2b, rlg_3;
        uint32_t res1 = 0, res2a = 0, res2b = 0, res3 = 0;
        (void)run_turn(p1, rlg_1, res1);
        const auto rtok_2a = run_turn(p2a, rlg_2a, res2a);
        const auto rtok_2b = run_turn(p2b, rlg_2b, res2b);
        const auto rtok_3 = run_turn(p3, rlg_3, res3);
        const float d2a = max_abs_diff(cold_2a, rlg_2a);
        const float d2b = max_abs_diff(cold_2b, rlg_2b);
        const float d3 = max_abs_diff(cold_3, rlg_3);
        check(res2a == 256u && d2a < 0.05f && rtok_2a == ctok_2a,
              rtag + ": YOCO prefix append resumed at 256 and matched cold (max_abs=" + std::to_string(d2a) + ")");
        check(res2b == 256u && d2b < 0.05f && rtok_2b == ctok_2b,
              rtag + ": YOCO long append resumed at 256 and matched cold (max_abs=" + std::to_string(d2b) + ")");
        check(res3 == 256u && d3 < 0.05f && rtok_3 == ctok_3,
              rtag + ": YOCO mid-gap rewind restored Turn 1 save point at exact 256 (res=" + std::to_string(res3) +
                  ") and matched cold (max_abs=" + std::to_string(d3) + ")");
    }

    // 3b) Cancelled multi-window prefill + resend, and direct partial-window stop before the final cone:
    //     - Server cancel path (PrefillCancelled mid-Window 1 + spec_abort): prefix_reuse() == 0 and resend matches cold.
    //     - Direct C++ partial-window stop (spec_prefill_step finishes pruned Window 0 without spec_abort):
    //       swa_retained_from blocks resuming at the SWA-less window boundary (falls back to 0 or an earlier save point).
    {
        auto eng = make_ds41_engine(g, cfg, 1024, {0, uint32_t(cfg.n_layer)}, {}, 0, /*reference_quant=*/true,
                                    0, nullptr, /*prompt_reuse=*/true, 0, "", false, /*prefill_int8=*/0);
        eng->set_ignore_eos(true);
        ds41_set_prefill_window(*eng, 128);
        auto &eds = static_cast<Ds41Cuda &>(*eng);

        // (a) Mid-prefill cancel during Window 1 + spec_abort + resend.
        eng->chunked_prefill()->spec_prefill_begin(p_win, 6, -1);
        check(eng->chunked_prefill()->spec_prefill_step(), tag + ": cancel test Window 0 completed with more left");
        bool cancelled = false;
        try {
            PrefillCancellation cancel([] { return true; });
            (void)eng->chunked_prefill()->spec_prefill_step();
        } catch (const PrefillCancelled &) {
            cancelled = true;
            eng->spec_abort(0);
        }
        check(cancelled, tag + ": Window 1 threw PrefillCancelled");
        check(eng->prefix_reuse(0, p_win) == 0u, tag + ": prefix_reuse is 0 after cancel + spec_abort");
        eng->spec_begin(p_win, 6, -1);
        std::vector<float> lg_resend;
        check(eng->first_logits(lg_resend), tag + ": resend after cancel first_logits ready");
        while (eng->spec_advance()) {}
        const auto tok_resend = eng->spec_finish(nullptr);
        const float d_resend = max_abs_diff(lg_win, lg_resend);
        check(d_resend < 1e-4f && tok_resend == tok_win,
              tag + ": resend after cancel matches cold YOCO (max_abs=" + std::to_string(d_resend) + ")");

        // (b) Direct partial-window stop from fresh state (no prior save point): Window 0 [0, 128) is pruned above cut=2,
        //     so prefix_reuse() must refuse to resume at 128 and fall back to 0.
        auto eng2 = make_ds41_engine(g, cfg, 1024, {0, uint32_t(cfg.n_layer)}, {}, 0, /*reference_quant=*/true,
                                     0, nullptr, /*prompt_reuse=*/true, 0, "", false, /*prefill_int8=*/0);
        eng2->set_ignore_eos(true);
        ds41_set_prefill_window(*eng2, 128);
        eng2->chunked_prefill()->spec_prefill_begin(p_win, 6, -1);
        check(eng2->chunked_prefill()->spec_prefill_step(), tag + ": partial stop Window 0 completed");
        check(eng2->prefix_reuse(0, p_win) == 0u,
              tag + ": partial pruned window without prior save point refuses resume at 128 (falls back to 0)");
        eng2->spec_begin(p_win, 6, -1);
        std::vector<float> lg_part;
        check(eng2->first_logits(lg_part), tag + ": resend after partial stop first_logits ready");
        while (eng2->spec_advance()) {}
        const auto tok_part = eng2->spec_finish(nullptr);
        const float d_part = max_abs_diff(lg_win, lg_part);
        check(d_part < 1e-4f && tok_part == tok_win,
              tag + ": resend after partial stop matches cold YOCO (max_abs=" + std::to_string(d_part) + ")");

        // (c) Direct partial-window stop after Turn 1 save point (at 256): Window [256, 384) of a 512-tok prompt is
        //     pruned above cut=2, so prefix_reuse() must fall back to Turn 1's save point at exact 256 (not 384).
        std::vector<uint32_t> p_t1(256), p_long(512);
        for (size_t i = 0; i < p_long.size(); ++i) p_long[i] = uint32_t((i * 11u + (i / 13u) * 5u + 3u) % V);
        p_t1.assign(p_long.begin(), p_long.begin() + 256);
        std::vector<float> lg_long_cold;
        const auto tok_long_cold = run_single_yoco(g, cfg, 1024, p_long, /*pf_win=*/128, 4, true, lg_long_cold);
        eng->spec_begin(p_t1, 4, -1);
        while (eng->spec_advance()) {}
        (void)eng->spec_finish(nullptr);
        eng->chunked_prefill()->spec_prefill_begin(p_long, 4, -1);
        check(eds.pf_session.cur.begin == 256u, tag + ": p_long resumed at Turn 1 save point 256");
        check(eng->chunked_prefill()->spec_prefill_step(), tag + ": p_long pruned window [256, 384) completed");
        check(eng->prefix_reuse(0, p_long) == 256u,
              tag + ": partial pruned window [256, 384) falls back to Turn 1 save point 256 (not 384)");
        eng->spec_begin(p_long, 4, -1);
        std::vector<float> lg_long_res;
        check(eng->first_logits(lg_long_res), tag + ": resend from Turn 1 save point first_logits ready");
        while (eng->spec_advance()) {}
        const auto tok_long_res = eng->spec_finish(nullptr);
        const float d_long = max_abs_diff(lg_long_cold, lg_long_res);
        check(d_long < 0.05f && tok_long_res == tok_long_cold,
              tag + ": resend from Turn 1 save point matches cold (max_abs=" + std::to_string(d_long) + ")");
    }

    // 4) DSpark context taps + ingest_context + draft() parity with YOCO active for BOTH cut_ratio=1 & 2,
    //    including full_total > dspark_ring_cap (1032) on both window (1539 tok) and super-prefill (4611 tok).
    {
        const std::string dspark_path = ds41_test_write_synth_dspark(dir, cfg);
        std::vector<uint32_t> p_ds(1539);
        for (size_t i = 0; i < p_ds.size(); ++i) p_ds[i] = uint32_t((i * 13u + (i / 19u) * 7u + 3u) % V);
        std::vector<float> lg_ds_ref, lg_ds_win, lg_ds_sp3, lg_ds_sref, lg_ds_sup;
        const auto t_ds_ref = run_single_yoco(g, cfg, 2048, p_ds, /*pf_win=*/0, 8, true, lg_ds_ref, dspark_path, 4);
        const auto t_ds_win = run_single_yoco(g, cfg, 2048, p_ds, /*pf_win=*/512, 8, true, lg_ds_win, dspark_path, 4);
        const auto t_ds_sp3 = run_split_yoco(g, cfg, 2048, 3, p_ds, /*pf_win=*/512, 8, true, lg_ds_sp3, dspark_path, 4);
        const float d_dsw = max_abs_diff(lg_ds_ref, lg_ds_win);
        const float d_dsp = max_abs_diff(lg_ds_win, lg_ds_sp3);
        check(d_dsw < 0.05f && t_ds_win == t_ds_ref,
              tag + ": DSpark + YOCO (1539 > ring_cap) 1-GPU matches chunked baseline (max_abs=" +
                  std::to_string(d_dsw) + ")");
        check(d_dsp < 1e-4f && t_ds_sp3 == t_ds_win,
              tag + ": DSpark + YOCO (1539 > ring_cap) 2-rank split (cut=3) matches 1-GPU (max_abs=" +
                  std::to_string(d_dsp) + ")");
        if (cut_ratio == 1) {
            SuperDiag ds_sdiag{};
            const auto t_ds_sref = run_single_yoco(g, cfg, 5120, p_sup, /*pf_win=*/2048, 6, true, lg_ds_sref,
                                                   dspark_path, 4);
            const auto t_ds_sup = run_single_yoco(g, cfg, 5120, p_sup, /*pf_win=*/4096, 6, true, lg_ds_sup,
                                                  dspark_path, 4, nullptr, &ds_sdiag);
            const float d_dss = max_abs_diff(lg_ds_sref, lg_ds_sup);
            check(ds_sdiag.used_super && d_dss < 0.05f && t_ds_sup == t_ds_sref,
                  tag + ": DSpark + YOCO super-prefill (4611 > ring_cap) matches window ref (max_abs=" +
                      std::to_string(d_dss) + ")");
        }
    }

    std::fprintf(stderr, "ds41 yoco parity (%s): win=%.2e sp2=%.2e sp3=%.2e sp4=%.2e sup=%.2e ssp2=%.2e ssp3=%.2e ssp4=%.2e\n",
                 tag.c_str(), d_win, d_sp2, d_sp3, d_sp4, d_sup, d_ssp2, d_ssp3, d_ssp4);
}

// 5) Host-staged pipe_ready (!h_in_vram, !topk_in_vram, layer_dq, n_full_subs >= 2, straddling pre_n > 0)
//    via VramBudget on 1-GPU and 2-rank splits (cut=2==cut_layer and cut=3).
void run_yoco_host_staged_pipe(const std::string &parent_dir) {
    const std::string tag = "synth-ds41-yoco-pipe";
    // H=256, K=4, swa_w=2048, cut_ratio=2:
    // - At 1-GPU total=16387 (M=4, pf_win=4096), dev_stream + pipe_ask (42 MiB) leaves >16 MiB headroom below
    //   dev_exact (59 MiB) and dev_stream + vram_state (61 MiB), cleanly forcing h_in_vram=false, pipe_ready=true,
    //   topk_in_vram=false, layer_dq!=nullptr, with n_full_subs=2 on L2/L3/L4 and odd out_start[2].
    // - At 2-rank split total=24579 (super_total=12289 -> M=3 per pass, 2 passes), Pass 0 is pruned above cut=2
    //   while Pass 1 straddles with n_full_subs=2 and host-staged pipe_ready + save_topk/load_topk!
    const std::string dir = write_yoco_exl3_fixture(parent_dir, tag.c_str(), /*cut_ratio=*/2,
                                                    /*swa_w=*/2048, /*H=*/256, /*K=*/4);
    DirCleanup cleanup{dir};
    const GgufFile g = gguf_open(dir);
    const Ds41Config cfg = ds41_parse_config(g);
    ds41_validate_schema(g, cfg);
    const uint32_t V = uint32_t(cfg.vocab);

    std::vector<uint32_t> p16(16387);
    for (size_t i = 0; i < p16.size(); ++i) p16[i] = uint32_t((i * 17u + (i / 23u) * 5u + 3u) % V);
    std::vector<float> lg_ref16, lg_pipe16;
    SuperDiag d16{};
    const auto tok_ref16 = run_single_yoco(g, cfg, 20480, p16, /*pf_win=*/2048, 4, true, lg_ref16);
    const auto tok_pipe16 = run_single_yoco(g, cfg, 20480, p16, /*pf_win=*/4096, 4, true, lg_pipe16, "", -1,
                                            nullptr, &d16, 0, /*force_host_pipe=*/true);
    const float diff16 = max_abs_diff(lg_ref16, lg_pipe16);
    check(d16.used_super && !d16.h_in_vram && !d16.topk_in_vram && d16.pipe_ready && d16.layer_dq && !d16.use_down_b,
          tag + ": 1-GPU hit host-staged pipe_ready + !h_in_vram + !topk_in_vram + layer_dq (used=" +
              std::to_string(d16.used_super) + " hv=" + std::to_string(d16.h_in_vram) + " tv=" +
              std::to_string(d16.topk_in_vram) + " pr=" + std::to_string(d16.pipe_ready) + " dq=" +
              std::to_string(d16.layer_dq) + " db=" + std::to_string(d16.use_down_b) + ")");
    check(diff16 < 0.05f && tok_pipe16 == tok_ref16,
          tag + ": 1-GPU host-staged pipe_ready YOCO matches window ref (max_abs=" + std::to_string(diff16) + ")");

    std::vector<uint32_t> p24(24579);
    for (size_t i = 0; i < p24.size(); ++i) p24[i] = uint32_t((i * 19u + (i / 29u) * 7u + 3u) % V);
    std::vector<float> lg_ref24, lg_sp2, lg_sp3;
    SuperDiag dsp2{}, dsp3{};
    const auto tok_ref24 = run_single_yoco(g, cfg, 28672, p24, /*pf_win=*/2048, 4, true, lg_ref24);
    const auto tok_sp2 = run_split_yoco(g, cfg, 28672, 2, p24, /*pf_win=*/4096, 4, true, lg_sp2, "", -1,
                                        &dsp2, 0, /*force_host_pipe=*/true);
    const auto tok_sp3 = run_split_yoco(g, cfg, 28672, 3, p24, /*pf_win=*/4096, 4, true, lg_sp3, "", -1,
                                        &dsp3, 0, /*force_host_pipe=*/true);
    const float diff_sp2 = max_abs_diff(lg_ref24, lg_sp2);
    const float diff_sp3 = max_abs_diff(lg_ref24, lg_sp3);
    check(dsp2.used_super && !dsp2.h_in_vram && !dsp2.topk_in_vram && dsp2.pipe_ready &&
          dsp3.used_super && !dsp3.h_in_vram && !dsp3.topk_in_vram && dsp3.pipe_ready,
          tag + ": 2-rank splits (cut=2, cut=3) hit host-staged pipe_ready + !h_in_vram + !topk_in_vram (sp2=" +
              std::to_string(dsp2.used_super) + "/" + std::to_string(dsp2.h_in_vram) + "/" +
              std::to_string(dsp2.topk_in_vram) + "/" + std::to_string(dsp2.pipe_ready) + " sp3=" +
              std::to_string(dsp3.used_super) + "/" + std::to_string(dsp3.h_in_vram) + "/" +
              std::to_string(dsp3.topk_in_vram) + "/" + std::to_string(dsp3.pipe_ready) + ")");
    check(diff_sp2 < 0.05f && tok_sp2 == tok_ref24,
          tag + ": 2-rank split (cut=2) host-staged pipe_ready YOCO matches ref (max_abs=" + std::to_string(diff_sp2) + ")");
    check(diff_sp3 < 0.05f && tok_sp3 == tok_ref24,
          tag + ": 2-rank split (cut=3) host-staged pipe_ready YOCO matches ref (max_abs=" + std::to_string(diff_sp3) + ")");
    std::fprintf(stderr, "ds41 yoco host-pipe parity: 1gpu=%.2e sp2=%.2e sp3=%.2e\n", diff16, diff_sp2, diff_sp3);
}
void run_prefill_det_tick_prof_parity(const std::string &iq_path) {
    const GgufFile g = gguf_open(iq_path);
    const Ds41Config cfg = ds41_parse_config(g);
    const uint32_t V = uint32_t(cfg.vocab);

    auto measure_fences = [&](bool disable_fast_path) -> uint64_t {
        auto eng = make_ds41_engine(g, cfg, 512, LayerRange{0, uint32_t(cfg.n_layer)}, {}, 0,
                                    /*reference_quant=*/true, 0, nullptr, false);
        eng->set_ignore_eos(true);
        ds41_set_prefill_window(*eng, 2048);
        auto &ds = static_cast<Ds41Cuda &>(*eng);
        std::vector<uint32_t> prompt(size_t(std::max(ds.chunk + 1, 192)));
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t((i * 7u + 3u) % V);
        check(ds.use_layer_major(prompt.size()), "det_tick parity fixture must use layer-major prefill");
        // Populate full VRAM banks for every layer so the fast-path guard bank->full_bank() succeeds.
        std::vector<int> all_ids(size_t(cfg.n_experts));
        for (int e = 0; e < cfg.n_experts; ++e) all_ids[size_t(e)] = e;
        for (int l = 0; l < cfg.n_layer; ++l) {
            (void) ds.bank->prepare(l, all_ids);
            ds.bank->wait_misses();
        }
        const size_t slot_b = ds.max_layer_slot_bytes;
        const size_t tier_blocks = 1u;
        char *tm = nullptr;
        struct PinFree { char **p; ~PinFree() { if (p && *p) cudaFreeHost(*p); } } guard{&tm};
        ds41_check(cudaMallocHost(reinterpret_cast<void **>(&tm), tier_blocks * slot_b),
                   "allocating det_tick parity HostExpertTier");
        auto load_fn = [slot_b](int l, int e, char *dst) {
            std::memset(dst, (l * 17 + e) & 0x7f, slot_b);
        };
        ds.host_tier = std::make_unique<HostExpertTier>(cfg.n_layer, cfg.n_experts, ds.layer_slot_bytes, nullptr, 0,
                                                        load_fn, 1, tier_blocks * slot_b, 1);
        ds.host_tier->attach(0, tm);
        tm = nullptr;  // owned by Ds41Cuda::~Ds41Cuda() via free_host_tier_chunk()
        ds.bank->set_host_tier(ds.host_tier.get(), /*prefetch=*/false, /*copy_back=*/false, /*scan_bypass=*/true);
        ds.host_tier_enabled_in_bank = true;
        ds.bank->set_deterministic(true, /*tier_lag=*/1u);
        // Seed the single HostTier block, mark it touched in the open GPU DMA epoch, and close that epoch
        // via tier_epoch() at the current det_epoch (demote() later fences iff det_epoch never advanced).
        {
            HostExpertTier::CpuLaneFetch f0{};
            ds.bank->begin_cpu_lane_fetch(0, {0}, f0);
            ds.bank->finish_cpu_lane_fetch(f0);
            ds.bank->release_host_tier_pins();
            ds.host_tier->touch_for_dma(0, 0);
            HostExpertTier::CpuLaneFetch f0_touch{};
            ds.bank->begin_cpu_lane_fetch(0, {0}, f0_touch);
            ds.bank->finish_cpu_lane_fetch(f0_touch);
            ds.bank->release_host_tier_pins();
        }
        std::vector<int> full_check;
        check(ds.bank->full_bank(0, full_check), "det_tick parity fixture must be full-bank on layer 0");
        ds.route_trace.prefill = disable_fast_path;
        eng->chunked_prefill()->spec_prefill_begin(prompt, 1, -1);
        while (eng->chunked_prefill()->spec_prefill_step()) {}
        // Poll tier_evs and evict the single HostTier block: fences iff det_epoch never advanced past step 0.
        uint64_t fenced = 0;
        {
            std::vector<const char *> ptrs;
            std::vector<int> blks;
            ds.bank->pin_host_tier_ram_hits_ext(0, {0}, ptrs, blks);
            ds.bank->unpin_host_tier_ext(0, blks);
            char *dst = ds.host_tier->demote(0, 1, [&]() {
                ++fenced;
                ds.host_tier->complete(ds.host_tier->mark() + 1);
            });
            check(dst != nullptr, "det_tick parity: demote reclaimed single HostTier block");
        }
        ds.bank->set_host_tier(nullptr);
        return fenced;
    };

    const uint64_t fences_fast = measure_fences(/*disable_fast_path=*/false);
    const uint64_t fences_fallback = measure_fences(/*disable_fast_path=*/true);
    check(fences_fast == fences_fallback && fences_fast == 0,
          "prefill_layer_major_window full-bank MMQ det_tick parity: fast_path fences=" +
              std::to_string(fences_fast) + " vs route_trace.prefill fences=" + std::to_string(fences_fallback));
}

void test_idle_reattach_single_and_split(const std::string &iq_path) {
    const GgufFile g = gguf_open(iq_path);
    const Ds41Config cfg = ds41_parse_config(g);
    const uint32_t ctx = 512, V = uint32_t(cfg.vocab);
    const uint32_t mid = uint32_t(cfg.n_layer / 2);
    constexpr size_t kChunkB = size_t(4) << 20;

    auto attach_test_tier = [&](Ds41Cuda &ds, size_t reserve_b) {
        std::vector<size_t> lb(ds.local.size(), size_t(64) << 10);
        for (size_t ll = 0; ll < ds.local.size() && ll < ds.layer_slot_bytes.size(); ++ll)
            if (ds.layer_slot_bytes[ll] > 0) lb[ll] = ds.layer_slot_bytes[ll];
        ds.host_tier = std::make_unique<HostExpertTier>(int(ds.local.size()), cfg.n_experts, lb, nullptr, 0,
                                                        [](int, int, char *) {}, 1, kChunkB, 4);
        ds.host_tier_plan.chunk_bytes = kChunkB;
        ds.host_tier_plan.reserve_bytes = reserve_b;
        ds.host_tier_min_viable_chunks = 1;
        ds.host_tier_min_blocks = 1;
        ds.host_tier_target_chunks = 4;
        ds.host_tier_fitted_once = true;
        ds.host_tier_reattach_block = Ds41HostTierBlock::None;
        char *c0 = ds.host_tier_chunks.alloc(0, kChunkB, 0, false, size_t(1) << 30, size_t(1) << 30);
        check(c0 != nullptr, "idle_reattach: initial chunk 0 allocated");
        if (c0) ds.host_tier->attach(0, c0);
    };

    // 1) Single-GPU: loan wakeup + restore, tight-RAM detach & zero-spin, RAM recovery via finish_request_idle()
    //    (without manual drain_idle while idle_pending is false), Resource-block wakeup on release_mm_img_host(),
    //    and zero-spin on stalled RAM-only refill queue.
    {
        auto eng = make_ds41_engine(g, cfg, ctx, {0, uint32_t(cfg.n_layer)}, {}, 0, true, 0, nullptr, false);
        auto &ds = static_cast<Ds41Cuda &>(*eng);
        check(!eng->drain_idle_collective() && !eng->idle_pending(),
              "single-GPU DS41 starts with non-collective drain_idle and idle_pending == false");
        eng->set_ignore_eos(true);
        const std::vector<uint32_t> tiny = {1u % V, 2u % V, 3u % V};
        (void)eng->generate_spec(tiny, 1, -1, nullptr);
        const int lent = ds.lend_device_memory(size_t(1) << 50);
        check(lent > 0 && eng->idle_pending(), "single-GPU lend_device_memory sets idle_pending == true");
        eng->drain_idle();
        check(ds.banks().lent().empty() && !eng->idle_pending(),
              "single-GPU drain_idle rebuilds lent banks and clears idle_pending");

        attach_test_tier(ds, size_t(1) << 50);
        eng->drain_idle();
        check(ds.host_tier->attached_chunks() == 0 &&
                  ds.host_tier_reattach_block == Ds41HostTierBlock::Ram && !eng->idle_pending(),
              "single-GPU drain_idle detaches and blocks as Ram under tight RAM with zero spin");
        (void)eng->generate_spec(tiny, 1, -1, nullptr);
        check(!eng->idle_pending() && ds.host_tier_reattach_block == Ds41HostTierBlock::Ram,
              "single-GPU request completion stays idle_pending == false while RAM remains tight");

        ds.host_tier_plan.reserve_bytes = size_t(64) << 20;
        (void)eng->generate_spec(tiny, 1, -1, nullptr);
        check(eng->idle_pending() && ds.host_tier_reattach_block == Ds41HostTierBlock::None,
              "single-GPU request completion detects recovered RAM and sets idle_pending == true");
        int single_calls = 0;
        while (eng->idle_pending() && single_calls < 6) {
            eng->drain_idle();
            ++single_calls;
        }
        check(single_calls == 3 && ds.host_tier->attached_chunks() == 4 && !eng->idle_pending(),
              "single-GPU drain_idle recovers 0->1->3->4 in 3 slices and clears idle_pending");

        ds.host_tier_chunks.free(3, ds.host_tier->detach(3));
        ds.host_tier_reattach_block = Ds41HostTierBlock::Resource;
        (void)eng->generate_spec(tiny, 1, -1, nullptr);
        check(!eng->idle_pending() && ds.host_tier_reattach_block == Ds41HostTierBlock::Resource,
              "single-GPU Resource block does not wake on short request without freeing resources");
        ds.mm_img_host.assign(1024, 1.0f);
        ds.release_mm_img_host();
        check(eng->idle_pending() && ds.host_tier_reattach_block == Ds41HostTierBlock::None,
              "single-GPU release_mm_img_host clears Resource block and publishes idle_pending");
        eng->drain_idle();
        check(ds.host_tier->attached_chunks() == 4 && !eng->idle_pending(),
              "single-GPU drain_idle re-attaches final chunk after release_mm_img_host");

        ds.host_tier->set_frequency_admission(true);
        ds.bank->set_host_tier(ds.host_tier.get(), /*prefetch=*/false, /*copy_back=*/false,
                               /*scan_bypass=*/true, /*decode_exclusive=*/false);
        ds.host_tier_enabled_in_bank = true;
        ds.bank->queue_refill(0, {0});
        ds.cluster_idle_pending.store(true, std::memory_order_release);
        eng->drain_idle();
        check(!eng->idle_pending(), "single-GPU stalled RAM-only refill queue clears idle_pending immediately");
    }

    // 2) 2-rank in-process split: follower rank 1 alone has 3 detached chunks (1/4 attached); spec_abort,
    //    prefill_state, and spec_finish propagate idle_pending() to rank 0, and collective drain_idle()
    //    recovers 1 chunk/call (3 calls -> 4/4).
    {
        auto comms = TpComm::make_inproc({0, 0});
        const std::array<LayerRange, 2> ranges{{{0, mid}, {mid, uint32_t(cfg.n_layer)}}};
        int r1_attached_after = -1;
        std::exception_ptr r1_err;
        std::mutex init_mu;
        std::condition_variable init_cv;
        bool r1_ready = false;

        std::thread th1([&] {
            std::unique_ptr<LockstepEngine> r1;
            try {
                auto inner = make_ds41_engine(g, cfg, ctx, ranges[1], comms[1], 0, true, 0, nullptr, true);
                auto *ds1 = static_cast<Ds41Cuda *>(inner.get());
                attach_test_tier(*ds1, size_t(64) << 20);
                r1 = std::make_unique<LockstepEngine>(std::move(inner), std::make_shared<YocoTpChannel>(comms[1]), 1);
                {
                    std::lock_guard<std::mutex> lk(init_mu);
                    r1_ready = true;
                }
                init_cv.notify_all();
                r1->follow();
                r1_attached_after = ds1->host_tier ? ds1->host_tier->attached_chunks() : -1;
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lk(init_mu);
                    r1_err = std::current_exception();
                    r1_ready = true;
                }
                comms[1]->shutdown();
                init_cv.notify_all();
            }
            r1.reset();
        });
        struct JoinGuard {
            std::shared_ptr<TpComm> comm;
            std::thread &th;
            bool armed = true;
            ~JoinGuard() {
                if (armed) {
                    if (comm) comm->shutdown();
                    if (th.joinable()) th.join();
                }
            }
        } guard{comms[0], th1, true};

        auto inner0 = make_ds41_engine(g, cfg, ctx, ranges[0], comms[0], 0, true, 0, nullptr, true);
        auto r0 = std::make_unique<LockstepEngine>(std::move(inner0), std::make_shared<YocoTpChannel>(comms[0]), 0);
        r0->attach_cleanup([&th1] { if (th1.joinable()) th1.join(); });
        guard.armed = false;
        {
            std::unique_lock<std::mutex> lk(init_mu);
            init_cv.wait(lk, [&] { return r1_ready; });
            if (r1_err) {
                auto err = r1_err;
                lk.unlock();
                comms[0]->shutdown();
                r0.reset();
                std::rethrow_exception(err);
            }
        }

        check(r0->drain_idle_collective(), "2-rank split reports drain_idle_collective == true");
        std::vector<uint32_t> prompt(24);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t((i * 7 + 5) % V);
        r0->set_ignore_eos(true);
        r0->spec_abort(0);
        check(r0->idle_pending(), "2-rank spec_abort propagates follower-only detached HostTier to rank 0");
        r0->prefill_state(prompt, 0);
        check(r0->idle_pending(), "2-rank prefill_state propagates follower-only detached HostTier to rank 0");
        (void)r0->generate_spec(prompt, 4, -1, nullptr);
        check(r0->idle_pending(), "2-rank spec_finish propagates follower-only detached HostTier to rank 0");
        int calls = 0;
        while (r0->idle_pending() && calls < 8) {
            r0->drain_idle();
            ++calls;
        }
        check(calls == 3 && !r0->idle_pending(),
              "2-rank collective drain_idle recovers follower HostTier at 1 chunk/call (3 calls) and clears idle_pending");
        r0->stop_followers();
        r0.reset();
        std::exception_ptr final_err;
        {
            std::lock_guard<std::mutex> lk(init_mu);
            final_err = r1_err;
        }
        check(!final_err && r1_attached_after == 4,
              "follower rank 1 recovered all 4/4 elastic HostTier chunks cleanly via collective drain_idle");
    }

    // 3) 2-rank asymmetric unusable teardown: follower marked unusable while tp is alive must shut down tp
    //    instead of silently skipping collective drain_idle() and deadlocking rank 0.
    {
        auto comms = TpComm::make_inproc({0, 0});
        const std::array<LayerRange, 2> ranges{{{0, mid}, {mid, uint32_t(cfg.n_layer)}}};
        std::mutex init_mu;
        std::condition_variable init_cv;
        bool r1_ready = false;

        std::thread th1([&] {
            std::unique_ptr<LockstepEngine> r1;
            try {
                auto inner = make_ds41_engine(g, cfg, ctx, ranges[1], comms[1], 0, true, 0, nullptr, true);
                static_cast<Ds41Cuda *>(inner.get())->unusable = true;
                r1 = std::make_unique<LockstepEngine>(std::move(inner), std::make_shared<YocoTpChannel>(comms[1]), 1);
                {
                    std::lock_guard<std::mutex> lk(init_mu);
                    r1_ready = true;
                }
                init_cv.notify_all();
                r1->follow();
            } catch (...) {
                comms[1]->shutdown();
                std::lock_guard<std::mutex> lk(init_mu);
                r1_ready = true;
                init_cv.notify_all();
            }
            r1.reset();
        });
        struct JoinGuard {
            std::shared_ptr<TpComm> comm;
            std::thread &th;
            bool armed = true;
            ~JoinGuard() {
                if (armed) {
                    if (comm) comm->shutdown();
                    if (th.joinable()) th.join();
                }
            }
        } guard{comms[0], th1, true};

        auto inner0 = make_ds41_engine(g, cfg, ctx, ranges[0], comms[0], 0, true, 0, nullptr, true);
        auto r0 = std::make_unique<LockstepEngine>(std::move(inner0), std::make_shared<YocoTpChannel>(comms[0]), 0);
        r0->attach_cleanup([&th1] { if (th1.joinable()) th1.join(); });
        guard.armed = false;
        {
            std::unique_lock<std::mutex> lk(init_mu);
            init_cv.wait(lk, [&] { return r1_ready; });
        }
        bool drain_threw = false;
        try { r0->drain_idle(); } catch (const std::exception &) { drain_threw = true; }
        check(drain_threw && !r0->available() && !r0->idle_pending(),
              "2-rank unusable follower shuts down tp on collective drain_idle without deadlocking rank 0");
        r0.reset();
    }
    std::puts("ds41 test: idle HostTier re-attach (1-GPU + 2-rank collective split) OK");
}
}  // namespace

int ds41_cuda_yoco_tests(const std::string &iq_path) {
    g_yoco_failures = 0;
    if (!device_caps(0).mma_m16n8) return 0;
    run_prefill_det_tick_prof_parity(iq_path);
    test_idle_reattach_single_and_split(iq_path);
    const std::string parent = std::filesystem::path(iq_path).parent_path().string();
    run_yoco_variant(parent, /*cut_ratio=*/1);
    run_yoco_variant(parent, /*cut_ratio=*/2);
    run_yoco_host_staged_pipe(parent);
    if (g_yoco_failures == 0) std::puts("ds41 test: YOCO exact causal-cone prefill parity OK");
    return g_yoco_failures;
}
