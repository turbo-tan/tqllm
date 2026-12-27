// DeepSeek-V4.1 CUDA serve extension tests (vision image injection, Engram masking, prefix reuse, and
// multi-format routed-expert parity). Part of test-ds41-cuda-parity (fixture from ds41_ref.cpp).
#include "cpu_iq.hpp"
#include "dequant.hpp"
#include "device_caps.hpp"
#include "ds41_config.hpp"
#include "ds41_cpu_ref.hpp"
#include "ds41_cuda_impl.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "hf_test_util.hpp"
#include "lockstep.hpp"
#include "platform/os_file.hpp"
#include "prefill_observer.hpp"
#include "quant_kernels.cuh"
#include "tp_comm.hpp"
#include "tqllm/model.hpp"
#include "weight_format.hpp"
#include "x3_record.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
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

namespace {

int g_failures = 0;
void check(bool ok, const std::string &what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++g_failures;
    }
}

void test_vision_images_and_reuse(const std::string &iq_path) {
    const GgufFile g = gguf_open(iq_path);
    const Ds41Config cfg = ds41_parse_config(g);
    const LayerRange range{0, uint32_t(cfg.n_layer)};
    const uint32_t ctx = 256, V = uint32_t(cfg.vocab);
    const int H = cfg.hidden;

    // Prompt with two odd-length image spans: [10, 25) (15 tokens) and [58, 71) (13 tokens, spans chunk-64 boundary).
    std::vector<uint32_t> p1(96);
    for (size_t i = 0; i < p1.size(); ++i) p1[i] = uint32_t((i * 5 + 3) % V);
    const uint32_t img_pad = V - 1;
    for (uint32_t i = 10; i < 25; ++i) p1[i] = img_pad;
    for (uint32_t i = 58; i < 71; ++i) p1[i] = img_pad;

    // Distinct device FP32 image embeddings.
    auto make_dev_emb = [&](size_t rows, float seed) {
        std::vector<float> h(rows * size_t(H));
        for (size_t i = 0; i < h.size(); ++i)
            h[i] = std::sin(seed + float(i % 257) * 0.031f) * 0.35f;
        float *d = nullptr;
        ds41_check(cudaMalloc(&d, h.size() * sizeof(float)), "allocating test image embeddings");
        ds41_check(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice),
                   "uploading test image embeddings");
        ds41_check(cudaStreamSynchronize(cudaStreamPerThread), "waiting for test image embeddings");  // the engine reads them on its stream
        return d;
    };
    float *d_img1 = make_dev_emb(15, 0.7f);
    float *d_img2 = make_dev_emb(13, 2.3f);
    float *d_img1_alt = make_dev_emb(15, 5.1f);
    struct FreeGuard {
        float *a, *b, *c;
        ~FreeGuard() { cudaFree(a); cudaFree(b); cudaFree(c); }
    } guard{d_img1, d_img2, d_img1_alt};

    const std::vector<Engine::PromptImage> ims_both = {
        {10u, 15, 1, d_img1, 101ull},
        {58u, 13, 1, d_img2, 202ull},
    };
    const std::vector<Engine::PromptImage> ims_one = {
        {10u, 15, 1, d_img1, 101ull},
    };
    const std::vector<Engine::PromptImage> ims_one_alt = {
        {10u, 15, 1, d_img1_alt, 999ull},
    };

    // 1) Chunked vs layer-major parity on prompt with two images (one crossing chunk boundary).
    auto eng_chunk = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, true);
    auto eng_lm = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, true);
    ds41_set_prefill_window(*eng_chunk, 0);
    ds41_set_prefill_window(*eng_lm, 256);
    eng_chunk->set_ignore_eos(true);
    eng_lm->set_ignore_eos(true);

    auto run_with_logits = [](Engine &eng, const std::vector<uint32_t> &ids, uint32_t limit,
                              std::vector<float> &lg_out) {
        eng.spec_begin(ids, limit, -1);
        check(eng.first_logits(lg_out), "first_logits valid right after spec_begin");
        while (eng.spec_advance()) {}
        return eng.spec_finish(nullptr);
    };

    eng_chunk->set_prompt_images(ims_both);
    std::vector<float> lg_chunk;
    const auto tok_chunk = run_with_logits(*eng_chunk, p1, 6, lg_chunk);
    check(lg_chunk.size() == size_t(V), "chunked image first_logits size matches vocab");

    eng_lm->set_prompt_images(ims_both);
    std::vector<float> lg_lm;
    const auto tok_lm = run_with_logits(*eng_lm, p1, 6, lg_lm);
    check(lg_lm.size() == size_t(V), "layer-major image first_logits size matches vocab");
    check(tok_chunk == tok_lm, "chunked vs layer-major DS41 prefill with images matches token-for-token");
    float max_diff = 0.f;
    for (size_t i = 0; i < lg_chunk.size(); ++i) {
        check(std::isfinite(lg_chunk[i]) && std::isfinite(lg_lm[i]), "image prefill logits are finite");
        max_diff = std::max(max_diff, std::fabs(lg_chunk[i] - lg_lm[i]));
    }
    std::fprintf(stderr, "ds41 vision chunked vs layer-major logits max_diff=%.6g\n", max_diff);
    check(max_diff < 0.15f, "chunked vs layer-major image logits agree within MMQ tolerance");

    // 1b) Strict cross-window layer-major parity (win=128 vs win=256) with an image spanning the 128 boundary:
    //     both paths use identical MMQ kernels, isolating image injection & Engram masking to < 1e-4f.
    {
        std::vector<uint32_t> p_span(160);
        for (size_t i = 0; i < p_span.size(); ++i) p_span[i] = uint32_t((i * 5 + 3) % V);
        for (uint32_t i = 10; i < 25; ++i) p_span[i] = img_pad;
        for (uint32_t i = 122; i < 135; ++i) p_span[i] = img_pad;
        const std::vector<Engine::PromptImage> ims_span = {
            {10u, 15, 1, d_img1, 101ull},
            {122u, 13, 1, d_img2, 202ull},
        };
        auto lm128 = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
        auto lm256 = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
        ds41_set_prefill_window(*lm128, 128);
        ds41_set_prefill_window(*lm256, 256);
        lm128->set_ignore_eos(true);
        lm256->set_ignore_eos(true);
        lm128->set_prompt_images(ims_span);
        lm256->set_prompt_images(ims_span);
        std::vector<float> lg128, lg256;
        const auto t128 = run_with_logits(*lm128, p_span, 4, lg128);
        const auto t256 = run_with_logits(*lm256, p_span, 4, lg256);
        float span_diff = 0.f;
        for (size_t i = 0; i < lg128.size(); ++i) span_diff = std::max(span_diff, std::fabs(lg128[i] - lg256[i]));
        std::fprintf(stderr, "ds41 vision win128 vs win256 cross-boundary logits max_diff=%.6g\n", span_diff);
        check(t128 == t256 && span_diff < 1e-4f,
              "layer-major win=128 vs win=256 with image crossing boundary matches within 1e-4f");
    }

    // 2) Image embeddings change logits vs text-only, AND changing placeholder token IDs inside image spans
    //    produces bit-identical logits (proves both token embedding and Engram hash/apply skip image positions).
    {
        auto eng_txt = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
        eng_txt->set_ignore_eos(true);
        std::vector<float> lg_txt;
        (void)run_with_logits(*eng_txt, p1, 2, lg_txt);
        float txt_diff = 0.f;
        for (size_t i = 0; i < lg_txt.size(); ++i) txt_diff = std::max(txt_diff, std::fabs(lg_txt[i] - lg_chunk[i]));
        check(txt_diff > 1e-2f, "prompt image embeddings visibly alter DS41 logits vs text-only");

        std::vector<uint32_t> p1_alt_pad = p1;
        for (uint32_t i = 10; i < 25; ++i) p1_alt_pad[i] = uint32_t((i * 3 + 1) % (V - 1));
        for (uint32_t i = 58; i < 71; ++i) p1_alt_pad[i] = uint32_t((i * 7 + 2) % (V - 1));
        auto eng_pad = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
        ds41_set_prefill_window(*eng_pad, 0);
        eng_pad->set_ignore_eos(true);
        eng_pad->set_prompt_images(ims_both);
        std::vector<float> lg_pad;
        const auto tok_pad = run_with_logits(*eng_pad, p1_alt_pad, 6, lg_pad);
        check(tok_pad == tok_chunk &&
              std::memcmp(lg_pad.data(), lg_chunk.data(), lg_pad.size() * sizeof(float)) == 0,
              "DS41 image span ignores placeholder token IDs (both embedding & Engram DEAD masking exact)");
    }

    // 3) Multi-turn prefix reuse with odd-length image + replaced image + mid-image divergence + lend/return.
    {
        std::vector<uint32_t> turn1(48);
        for (size_t i = 0; i < turn1.size(); ++i) turn1[i] = uint32_t((i * 7 + 5) % V);
        for (uint32_t i = 10; i < 25; ++i) turn1[i] = img_pad;

        auto eng = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, true);
        eng->set_ignore_eos(true);
        eng->set_prompt_images(ims_one);
        const auto t1_tok = eng->generate_spec(turn1, 4, -1, nullptr);

        // Turn 2: extends turn1 with same image key=101 -> reuses past position 25 and matches fresh engine.
        std::vector<uint32_t> turn2 = turn1;
        turn2.insert(turn2.end(), t1_tok.begin(), t1_tok.end());
        for (int j = 0; j < 8; ++j) turn2.push_back(uint32_t((j * 11 + 2) % V));
        const uint32_t r2 = eng->prefix_reuse(0, turn2, ims_one);
        check(r2 >= 48u, "prefix_reuse hits past identical odd-length image span");
        eng->set_prompt_images(ims_one);
        const auto t2_reuse = eng->generate_spec(turn2, 6, -1, nullptr);

        auto fresh2 = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
        fresh2->set_ignore_eos(true);
        fresh2->set_prompt_images(ims_one);
        const auto t2_fresh = fresh2->generate_spec(turn2, 6, -1, nullptr);
        check(t2_reuse == t2_fresh, "Turn-2 prefix reuse past image matches fresh prefill token-for-token");

        // Turn 3: same tokens, DIFFERENT image key=999 at [10, 25) -> must stop at <= 10.
        const uint32_t r3 = eng->prefix_reuse(0, turn2, ims_one_alt);
        check(r3 <= 10u, "prefix_reuse stops before replaced image with different content key");
        eng->set_prompt_images(ims_one_alt);
        const auto t3_reuse = eng->generate_spec(turn2, 6, -1, nullptr);

        auto fresh3 = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
        fresh3->set_ignore_eos(true);
        fresh3->set_prompt_images(ims_one_alt);
        const auto t3_fresh = fresh3->generate_spec(turn2, 6, -1, nullptr);
        check(t3_reuse == t3_fresh, "Turn-3 replaced image recomputes from before image and matches fresh");

        // Mid-image divergence check: prompt diverges at pos 15 inside [10, 25) -> resume backs down to <= 10.
        std::vector<uint32_t> mid_div = turn2;
        mid_div[15] = (mid_div[15] + 1) % V;
        const uint32_t r_mid = eng->prefix_reuse(0, mid_div, ims_one_alt);
        check(r_mid <= 10u, "prefix_reuse never lands mid-image on divergence inside odd-length span");

        // lend_device_memory / return_device_memory round-trip including deferred refill under VRAM pressure:
        // when headroom is tight, return_device_memory() must defer without cannibalizing healthy banks (drops_oom == 0),
        // then rebuild cleanly on a follow-up return_device_memory() or drain_idle() once VRAM frees up.
        auto &ds = static_cast<Ds41Cuda &>(*eng);
        check(ds.lend_device_memory(1) == 0, "lend_device_memory(1) lends 0 banks when VRAM is free");
        const int lent = ds.lend_device_memory(size_t(1) << 50);
        check(lent > 0 && !ds.banks().lent().empty(), "lend_device_memory under huge ask releases expert banks");
        {
            const int defer_layer = ds.banks().lent().begin()->first;
            const size_t saved_sb = ds.layer_slot_bytes[size_t(defer_layer)];
            const uint64_t drops_oom_before = ds.cache_stats().drops_oom;
            ds.layer_slot_bytes[size_t(defer_layer)] = std::numeric_limits<size_t>::max() / 2;
            ds.return_device_memory();
            check(ds.banks().lent().count(defer_layer) == 1 && !ds.bank->bank_ready(defer_layer),
                  "return_device_memory defers lent bank when VRAM headroom is insufficient");
            check(ds.cache_stats().drops_oom == drops_oom_before,
                  "deferred return_device_memory never cannibalizes healthy banks");
            ds.layer_slot_bytes[size_t(defer_layer)] = saved_sb;
            ds.return_device_memory();
            check(ds.banks().lent().empty() && ds.bank->bank_ready(defer_layer),
                  "follow-up return_device_memory rebuilds deferred bank once headroom returns");
            check(ds.cache_stats().drops_oom == drops_oom_before,
                  "follow-up return_device_memory preserves zero OOM bank drops");
            // drain_idle() also refills any deferred lent layers.
            const int lent2 = ds.lend_device_memory(size_t(1) << 50);
            check(lent2 > 0 && !ds.banks().lent().empty(), "second lend_device_memory releases banks for drain_idle test");
            eng->drain_idle();
            check(ds.banks().lent().empty() && ds.bank->bank_ready(defer_layer),
                  "drain_idle rebuilds deferred lent banks");
            // Zero-slot / unbankable lent entries have nothing to refill and are erased immediately.
            ds.banks().add_lent(ds.bank->layers(), {0});
            ds.return_device_memory();
            check(ds.banks().lent().empty(),
                  "return_device_memory erases zero-slot lent entries instead of deferring");
        }
        eng->set_prompt_images(ims_one_alt);
        const auto t3_after_lend = eng->generate_spec(turn2, 6, -1, nullptr);
        check(t3_after_lend == t3_fresh, "generation matches after lend_device_memory + return_device_memory");
        check(ds.mm_img_host.empty() && ds.mm_img_host.capacity() == 0,
              "mm_img_host is released after generate_spec finishes prefill");

        // Host-backed prompt image storage without prefix-reuse bypass: clear cached prefix so [10, 25) is
        // genuinely injected from mm_img_host after cudaFree(d_ephemeral), on both chunked and layer-major paths.
        {
            eng->spec_abort(0);
            float *d_ephemeral = make_dev_emb(15, 5.1f);
            const std::vector<Engine::PromptImage> ims_ephemeral = {{10u, 15, 1, d_ephemeral, 999ull}};
            eng->set_prompt_images(ims_ephemeral);
            check(!ds.mm_img_host.empty(), "set_prompt_images populates host-backed mm_img_host");
            check(cudaFree(d_ephemeral) == cudaSuccess, "cudaFree caller image buffer immediately after set_prompt_images");
            check(eng->prefix_reuse(0, turn2, ims_ephemeral) == 0u,
                  "spec_abort cleared prefix cache so ephemeral test genuinely executes image injection");
            const auto t3_after_free = eng->generate_spec(turn2, 6, -1, nullptr);
            check(t3_after_free == t3_fresh,
                  "chunked prefill matches after freeing caller device image buffer before spec_begin");
            check(ds.mm_img_host.empty() && ds.mm_img_host.capacity() == 0,
                  "chunked prefill releases mm_img_host upon completion");

            // Same ephemeral cudaFree verification on layer-major prefill (win=128).
            auto lm_eph = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
            ds41_set_prefill_window(*lm_eph, 128);
            lm_eph->set_ignore_eos(true);
            auto &ds_lm = static_cast<Ds41Cuda &>(*lm_eph);
            float *d_lm1 = make_dev_emb(15, 0.7f);
            float *d_lm2 = make_dev_emb(13, 2.3f);
            lm_eph->set_prompt_images({{10u, 15, 1, d_lm1, 101ull}, {58u, 13, 1, d_lm2, 202ull}});
            check(!ds_lm.mm_img_host.empty(), "layer-major set_prompt_images populates mm_img_host");
            check(cudaFree(d_lm1) == cudaSuccess && cudaFree(d_lm2) == cudaSuccess,
                  "cudaFree caller buffers immediately after layer-major set_prompt_images");
            const auto tok_lm_eph = lm_eph->generate_spec(p1, 6, -1, nullptr);
            check(tok_lm_eph == tok_lm, "layer-major prefill matches after freeing caller device image buffers");
            check(ds_lm.mm_img_host.empty() && ds_lm.mm_img_host.capacity() == 0,
                  "layer-major prefill releases mm_img_host upon completion");
        }

        // mm_img_host cleanup on set_prompt_images({}), spec_abort(), and spec_prefill_begin() validation throws.
        eng->set_prompt_images(ims_one_alt);
        check(!ds.mm_img_host.empty(), "set_prompt_images populates mm_img_host before clear");
        eng->set_prompt_images({});
        check(ds.mm_img_host.empty() && ds.mm_img_host.capacity() == 0,
              "set_prompt_images({}) immediately releases mm_img_host");

        eng->set_prompt_images(ims_one_alt);
        eng->spec_abort(0);
        check(ds.mm_img_host.empty() && ds.mm_img_host.capacity() == 0,
              "spec_abort releases mm_img_host");

        eng->set_prompt_images(ims_one_alt);
        bool threw_empty = false;
        try { eng->chunked_prefill()->spec_prefill_begin({}, 4, -1); } catch (const std::invalid_argument &) { threw_empty = true; }
        check(threw_empty && ds.mm_img_host.empty() && ds.mm_img_host.capacity() == 0,
              "spec_prefill_begin validation throw releases mm_img_host");

        // Reject mutating prompt images while a chunked prefill session is active.
        eng->set_prompt_images(ims_one_alt);
        eng->chunked_prefill()->spec_prefill_begin(turn2, 6, -1);
        bool threw_active = false;
        try { eng->set_prompt_images(ims_one_alt); } catch (const std::logic_error &) { threw_active = true; }
        check(threw_active && !ds.mm_img_host.empty(),
              "non-empty set_prompt_images rejects active prefill without clobbering mm_img_host");
        while (eng->chunked_prefill()->spec_prefill_step()) {}
        while (eng->spec_advance()) {}
        const auto t3_after_active_guard = eng->spec_finish(nullptr);
        check(t3_after_active_guard == t3_fresh && ds.mm_img_host.empty() && ds.mm_img_host.capacity() == 0,
              "active prefill completes cleanly and releases mm_img_host after rejected set_prompt_images");
    }

    // 4) 2-GPU split-layer parity with images (rank 0 keeps embeddings, lockstep sends ImageSpan geometry to rank 1).
    int devices = 0;
    if (cudaGetDeviceCount(&devices) == cudaSuccess && devices >= 2 && device_caps(1).mma_m16n8) {
        const int port = 13100 + int(os::process_id() % 3000);  // below 32768: Linux gives higher ports to connections
        auto open_split = [&](int id) {
            EngineOptions sopt;
            sopt.split_layers = true;
            sopt.tp_world = 2;
            sopt.tp_rank = id;
            sopt.tp_peer = "127.0.0.1";
            sopt.tp_port = port;
            sopt.fit = false;
            sopt.prompt_cache = true;
            sopt.prompt_cache_set = true;
            const auto st = cudaSetDevice(id);
            if (st != cudaSuccess) throw std::runtime_error(cudaGetErrorString(st));
            return std::make_unique<Model>(iq_path, "", ctx, 1, sopt);
        };
        auto peer = std::async(std::launch::async, [&] {
            auto m1 = open_split(1);
            m1->follow();
        });
        {
            auto m0 = open_split(0);
            m0->set_ignore_eos(true);
            const std::vector<Model::PromptImage> m_ims = {
                {10u, 15, 1, d_img1, 101ull},
                {58u, 13, 1, d_img2, 202ull},
            };
            m0->set_prompt_images(m_ims);
            const auto s_tok = m0->generate_spec(p1, 6, -1, nullptr);
            check(s_tok == tok_lm, "2-GPU split-layer with prompt images matches 1-GPU token-for-token");

            std::vector<uint32_t> p2 = p1;
            p2.insert(p2.end(), s_tok.begin(), s_tok.end());
            p2.push_back(7u % V);
            check(m0->prefix_reuse(0, p2, m_ims) >= uint32_t(p1.size()),
                  "2-GPU split-layer prefix_reuse hits past both images");
            m0->set_prompt_images(m_ims);
            const auto s_t2 = m0->generate_spec(p2, 4, -1, nullptr);

            eng_lm->set_prompt_images(ims_both);
            const auto r_t2 = eng_lm->generate_spec(p2, 4, -1, nullptr);
            check(s_t2 == r_t2, "2-GPU split-layer Turn-2 image prefix reuse matches 1-GPU");
        }
        peer.get();
        std::puts("ds41 test: 2-GPU vision image parity OK");
    }
    std::puts("ds41 test: vision images and reuse OK");
}

// Deterministic finite-scale GGUF raw bytes for any supported quantized expert format (cols % 256 == 0).
std::vector<char> make_valid_quant_bytes(uint32_t ggml_type, int rows, int cols, uint32_t seed) {
    if (ggml_type == GGML_F32) {
        const size_t n = size_t(rows) * size_t(cols);
        std::vector<char> raw(n * sizeof(float));
        auto * dst = reinterpret_cast<float *>(raw.data());
        for (size_t i = 0; i < n; ++i)
            dst[i] = float(int((i * 31u + seed * 13u) & 63u) - 32) * 0.001f;
        return raw;
    }
    uint64_t elems = 0, bbytes = 0;
    if (!gguf_block_layout(ggml_type, elems, bbytes) || elems == 0 || (uint64_t(cols) % elems) != 0)
        throw std::invalid_argument("unsupported ggml_type in make_valid_quant_bytes");
    const size_t nblk = size_t(rows) * (size_t(cols) / size_t(elems));
    std::vector<char> raw(nblk * size_t(bbytes), 0);
    // Small normal FP16 scales calibrated to each format's integer range so dequantized weights stay in ~[-0.1, 0.1].
    auto put_h16 = [](char *dst, uint16_t h) { std::memcpy(dst, &h, 2); };
    for (size_t b = 0; b < nblk; ++b) {
        char *blk = raw.data() + b * size_t(bbytes);
        for (size_t j = 0; j < size_t(bbytes); ++j)
            blk[j] = char(uint8_t((b * 31u + j * 17u + seed * 13u) & 0xFFu));
        const uint16_t sc_small = uint16_t(0x1000u + ((b + seed) & 3u) * 0x0100u);  // ~2^-11
        const uint16_t sc_tiny = uint16_t(0x0400u + ((b + seed) & 3u) * 0x0080u);   // ~2^-14
        const uint16_t mn_tiny = uint16_t(0x0400u + ((b + seed) & 1u) * 0x0080u);
        switch (ggml_type) {
            case GGML_Q8_0:
            case GGML_IQ4_NL:
            case GGML_IQ2_XXS:
            case GGML_IQ2_XS:
            case GGML_IQ2_S:
            case GGML_IQ1_S:
            case GGML_IQ3_XXS:
                put_h16(blk, sc_small);
                break;
            case GGML_IQ4_XS:
            case GGML_IQ3_S:
                put_h16(blk, sc_tiny);
                break;
            case GGML_Q4_K:
            case GGML_Q5_K:
                put_h16(blk, sc_tiny);
                put_h16(blk + 2, mn_tiny);
                break;
            case GGML_Q2_K:
                put_h16(blk + 80, sc_small);
                put_h16(blk + 82, sc_small);
                break;
            case GGML_Q3_K:
                put_h16(blk + 108, sc_small);
                break;
            case GGML_Q6_K:
                put_h16(blk + 208, sc_tiny);
                break;
            case GGML_IQ1_M: {
                // IQ1_M stores 12-bit FP16 scale exponent+mantissa top bits in the high 4 bits of scales[0..3] (bytes 48..55).
                for (int s = 0; s < 4; ++s) {
                    const uint16_t v = uint16_t((((sc_small >> (4 * s)) & 0xFu) << 12) |
                                                (uint16_t((b + s + seed) & 7u) << 0) |
                                                (uint16_t((b + s + 1u) & 7u) << 3) |
                                                (uint16_t((b + s + 2u) & 7u) << 6) |
                                                (uint16_t((b + s + 3u) & 7u) << 9));
                    std::memcpy(blk + 48 + s * 2, &v, 2);
                }
                break;
            }
            case GGML_MXFP4:
                blk[0] = char(uint8_t(119u + ((b + seed) & 3u)));
                break;
            default:
                break;
        }
    }
    return raw;
}

void test_gguf_load_into_parity() {
    if (!has_mma_m16n8()) return;
    const uint32_t types[] = {
        GGML_Q8_0, GGML_Q2_K, GGML_Q3_K, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K,
        GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ3_XXS, GGML_IQ1_S, GGML_IQ4_NL,
        GGML_IQ3_S, GGML_IQ2_S, GGML_IQ4_XS, GGML_IQ1_M, GGML_MXFP4,
    };
    constexpr int rows = 16, cols = 256;
    for (uint32_t ty : types) {
        const WeightFormat *wf = expert_weight_format(ty);
        check(wf != nullptr, "expert_weight_format non-null for GGML type " + std::to_string(ty));
        if (!wf) continue;
        const WeightFormat *rf = wf->runtime_expert_format();
        check(rf && rf->has_expert_matvec(), "runtime_expert_format has_expert_matvec for type " + std::to_string(ty));
        check(wf->has_load_into() && wf->has_row_split_load_into(),
              "has_load_into & has_row_split_load_into true for type " + std::to_string(ty));
        const size_t rb = wf->row_bytes(cols), ab = wf->aux_row_bytes(cols);
        check(rb > 0 && ab > 0, "positive row_bytes & aux_row_bytes for type " + std::to_string(ty));

        const auto raw = make_valid_quant_bytes(ty, rows, cols, 100u + ty);
        std::vector<void *> dev_ptrs;
        std::vector<std::vector<char>> uploaded;
        auto cleanup = [&] { for (void *p : dev_ptrs) cudaFree(p); dev_ptrs.clear(); };
        auto up = [&](const void *src, size_t bytes) -> const void * {
            void *p = nullptr;
            ds41_check(cudaMalloc(&p, bytes), "allocating load_into parity device buffer");
            dev_ptrs.push_back(p);
            ds41_check(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice), "uploading load_into parity buffer");
            uploaded.emplace_back(static_cast<const char *>(src), static_cast<const char *>(src) + bytes);
            return p;
        };
        try {
            const Mat loaded = wf->load(raw, rows, cols, up, nullptr);
            ds41_check(cudaDeviceSynchronize(), "sync after load() in load_into parity");
            check(uploaded.size() == 2u, "load() uploaded data + aux for type " + std::to_string(ty));
            check(loaded.fmt == rf, "load() Mat::fmt matches runtime_expert_format() for type " + std::to_string(ty));

            // Full load_into into non-zero poisoned buffers (catches missing padding/code zeroing).
            std::vector<char> dst_w(size_t(rows) * rb, char(0xA5));
            std::vector<char> dst_a(size_t(rows) * ab, char(0x5A));
            Mat out{};
            const bool ok = wf->load_into(raw.data(), raw.size(), rows, cols,
                                          dst_w.data(), dst_w.size(), dst_a.data(), dst_a.size(), out);
            check(ok, "load_into() succeeded for type " + std::to_string(ty));
            check(out.type == loaded.type && out.fmt == loaded.fmt && out.p == dst_w.data() && out.aux == dst_a.data(),
                  "load_into() metadata matches load() for type " + std::to_string(ty));
            check(dst_w == uploaded[0] && dst_a == uploaded[1],
                  "load_into() bytes identical to load() for type " + std::to_string(ty));

            // Row-split load_into (2 halves) must match full load_into byte-for-byte.
            std::vector<char> sp_w(size_t(rows) * rb, char(0xCC));
            std::vector<char> sp_a(size_t(rows) * ab, char(0x33));
            Mat out0{}, out1{};
            const size_t half_raw = raw.size() / 2, half_w = sp_w.size() / 2, half_a = sp_a.size() / 2;
            const bool ok0 = wf->load_into(raw.data(), half_raw, rows / 2, cols,
                                           sp_w.data(), half_w, sp_a.data(), half_a, out0);
            const bool ok1 = wf->load_into(raw.data() + half_raw, half_raw, rows / 2, cols,
                                           sp_w.data() + half_w, half_w, sp_a.data() + half_a, half_a, out1);
            check(ok0 && ok1 && sp_w == dst_w && sp_a == dst_a,
                  "row-split load_into() matches full load_into() for type " + std::to_string(ty));
            cleanup();
        } catch (...) {
            cleanup();
            throw;
        }
    }
    std::puts("ds41 test: GGUF load_into parity (16 expert formats) OK");
}

void test_gguf_cpu_lane_parity() {
    // End-to-end parity between production WeightFormat::load_into() -> HostTierCpuExec and exact
    // FP32 dequantize_host_rows() SwiGLU across all 16 GGUF expert formats + UD-Q2_K_XL heterogeneous layers.
    constexpr int H = 512, F = 256, N_TOK = 5;
    HostTierCpuExec exec(H, F, 4);
    std::vector<float> x(size_t(N_TOK) * size_t(H));
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(float(i) * 0.037f + 0.2f) * 0.5f;

    auto bf2f = [](uint16_t b) {
        const uint32_t u = uint32_t(b) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };

    auto verify_layer = [&](const char *label, uint32_t tg, uint32_t tu, uint32_t td) {
        const uint32_t tys[3] = {tg, tu, td};
        const int rs[3] = {F, F, H}, cs[3] = {H, H, F};
        HostTierCpuLayerDesc desc{};
        desc.gate_type = tg;
        desc.up_type = tu;
        desc.down_type = td;
        desc.swiglu_limit = 7.0f;

        std::vector<std::vector<char>> raws(3);
        std::vector<char> blk;
        for (int p = 0; p < 3; ++p) {
            const WeightFormat *wf = expert_weight_format(tys[p]);
            check(wf && wf->has_load_into(), std::string(label) + ": load_into available");
            const size_t wb = wf->row_bytes(cs[p]) * size_t(rs[p]);
            const size_t ab = wf->aux_row_bytes(cs[p]) * size_t(rs[p]);
            desc.piece[size_t(2 * p)] = wb;
            desc.piece[size_t(2 * p + 1)] = ab;
            raws[size_t(p)] = make_valid_quant_bytes(tys[p], rs[p], cs[p], uint32_t(700 + p * 31 + tys[p]));
            const size_t off = blk.size();
            blk.resize(off + wb + ab, char(0xA5));
            Mat m{};
            check(wf->load_into(raws[size_t(p)].data(), raws[size_t(p)].size(), rs[p], cs[p],
                                blk.data() + off, wb, ab ? (blk.data() + off + wb) : nullptr, ab, m),
                  std::string(label) + ": load_into succeeded");
        }
        check(HostTierCpuExec::supports_layer(desc, H, F), std::string(label) + ": HostTierCpuExec supports_layer");

        // Exact FP32 reference via dequantize_host_rows().
        std::vector<float> wg(size_t(F) * size_t(H)), wu(size_t(F) * size_t(H)), wd(size_t(H) * size_t(F));
        dequantize_host_rows(tg, raws[0].data(), wg.data(), size_t(F), size_t(H));
        dequantize_host_rows(tu, raws[1].data(), wu.data(), size_t(F), size_t(H));
        dequantize_host_rows(td, raws[2].data(), wd.data(), size_t(H), size_t(F));

        std::vector<HostTierCpuAssignment> asgs(N_TOK);
        for (int t = 0; t < N_TOK; ++t) asgs[size_t(t)] = {t, t, 0, blk.data()};
        std::vector<uint16_t> out_bf(size_t(N_TOK) * size_t(H), 0);
        exec.run(desc, x.data(), N_TOK, asgs.data(), N_TOK, out_bf.data());

        double max_err = 0.0, max_ref = 0.0;
        auto uses_int8_act = [](uint32_t t) {
            return t == GGML_Q4_K || t == GGML_Q5_K || t == GGML_Q6_K || t == GGML_Q8_0 || t == GGML_MXFP4 ||
                   cpu::iq_bank_q8_supported(t);
        };
        const bool any_kq_int8_act = uses_int8_act(tg) || uses_int8_act(tu) || uses_int8_act(td);
        for (int t = 0; t < N_TOK; ++t) {
            const float *xt = x.data() + size_t(t) * size_t(H);
            std::vector<float> act(static_cast<size_t>(F), 0.f);
            for (int r = 0; r < F; ++r) {
                double sg = 0.0, su = 0.0;
                for (int c = 0; c < H; ++c) {
                    sg += double(wg[size_t(r) * size_t(H) + size_t(c)]) * double(xt[c]);
                    su += double(wu[size_t(r) * size_t(H) + size_t(c)]) * double(xt[c]);
                }
                const float g = std::min(float(sg), 7.0f);
                const float u = std::clamp(float(su), -7.0f, 7.0f);
                act[size_t(r)] = (g / (1.0f + std::exp(-g))) * u;
            }
            for (int r = 0; r < H; ++r) {
                double sd = 0.0;
                for (int c = 0; c < F; ++c) sd += double(wd[size_t(r) * size_t(F) + size_t(c)]) * double(act[size_t(c)]);
                const double got = bf2f(out_bf[size_t(t) * size_t(H) + size_t(r)]);
                check(std::isfinite(got), std::string(label) + ": finite output");
                max_ref = std::max(max_ref, std::fabs(sd));
                max_err = std::max(max_err, std::fabs(got - sd));
            }
        }
        const double rel = max_err / std::max(1e-6, max_ref);
        const double tol = any_kq_int8_act ? 0.03 : 0.01;  // BF16 output rounding + int8 act quant for K-quants
        check(rel < tol, std::string(label) + ": CPU-lane load_into vs FP32 ref rel=" + std::to_string(rel));
    };

    // Every single GGUF expert format homogenously + UD-Q2_K_XL heterogeneous combos.
    const uint32_t all_16[] = {
        GGML_Q8_0, GGML_Q2_K, GGML_Q3_K, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K,
        GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ3_XXS, GGML_IQ1_S, GGML_IQ4_NL,
        GGML_IQ3_S, GGML_IQ2_S, GGML_IQ4_XS, GGML_IQ1_M, GGML_MXFP4,
    };
    for (uint32_t ty : all_16) {
        const std::string lbl = "type_" + std::to_string(ty);
        verify_layer(lbl.c_str(), ty, ty, ty);
    }
    verify_layer("UD-Q2_K_XL_L0", GGML_IQ2_XS, GGML_IQ2_XS, GGML_MXFP4);
    verify_layer("UD-Q2_K_XL_L24", GGML_IQ2_S, GGML_IQ2_S, GGML_IQ3_S);
    verify_layer("UD-Q2_K_XL_L25", GGML_IQ3_XXS, GGML_IQ3_XXS, GGML_IQ3_S);
    verify_layer("mix_Q2K_Q3K_IQ4XS", GGML_Q2_K, GGML_Q3_K, GGML_IQ4_XS);
    std::puts("ds41 test: GGUF CPU-lane load_into parity (all 16 formats + UD-Q2_K_XL mixes) OK");
}

void test_mixed_gguf_routed_parity(const std::string &iq_path) {
    if (!has_mma_m16n8()) return;
    const GgufFile base = gguf_open(iq_path);
    const Ds41Config cfg = ds41_parse_config(base);
    const int H = cfg.hidden, F = cfg.ff_exp, E = cfg.n_experts;
    const LayerRange range{0, uint32_t(cfg.n_layer)};
    const uint32_t ctx = 128;

    auto run_mix = [&](const char *label, const uint32_t types[6][3]) {
        struct RawTensor {
            std::string name;
            uint32_t type = 0;
            std::vector<uint64_t> ne;
            std::vector<char> data;
        };
        std::vector<RawTensor> raws;
        raws.reserve(18);
        for (int l = 0; l < 6; ++l) {
            const std::string prefix = "blk." + std::to_string(l) + ".";
            const char *names[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
            const int cols[3] = {H, H, F};
            const int rows[3] = {F, F, H};
            for (int p = 0; p < 3; ++p) {
                const uint32_t ty = types[l][p];
                raws.push_back({prefix + names[p], ty, {uint64_t(cols[p]), uint64_t(rows[p]), uint64_t(E)},
                                make_valid_quant_bytes(ty, rows[p] * E, cols[p], uint32_t(500 + l * 17 + p * 7))});
            }
        }
        const std::string shard_path = iq_path + ".mix-" + std::string(label) + ".gguf";
        struct RmGuard {
            std::string p;
            ~RmGuard() { if (!p.empty()) std::remove(p.c_str()); }
        } rm_guard{shard_path};
        {
            std::string hdr = "GGUF";
            auto put_u32 = [&](uint32_t v) { hdr.append(reinterpret_cast<const char *>(&v), 4); };
            auto put_u64 = [&](uint64_t v) { hdr.append(reinterpret_cast<const char *>(&v), 8); };
            put_u32(3u);
            put_u64(raws.size());
            put_u64(0u);
            uint64_t off = 0;
            std::vector<uint64_t> offs;
            offs.reserve(raws.size());
            for (const auto &rt : raws) {
                off = (off + 31u) & ~uint64_t(31u);
                offs.push_back(off);
                put_u64(rt.name.size());
                hdr.append(rt.name);
                put_u32(uint32_t(rt.ne.size()));
                for (uint64_t d : rt.ne) put_u64(d);
                put_u32(rt.type);
                put_u64(off);
                off += rt.data.size();
            }
            const size_t data_start = (hdr.size() + 31u) & ~size_t(31u);
            hdr.resize(data_start, '\0');
            std::ofstream out(shard_path, std::ios::binary | std::ios::trunc);
            out.write(hdr.data(), std::streamsize(hdr.size()));
            uint64_t cur = 0;
            for (size_t i = 0; i < raws.size(); ++i) {
                while (cur < offs[i]) { out.put('\0'); ++cur; }
                out.write(raws[i].data.data(), std::streamsize(raws[i].data.size()));
                cur += raws[i].data.size();
            }
            check(bool(out), std::string(label) + ": wrote synthetic expert GGUF shard");
        }
        const GgufFile shard_g = gguf_open_shard(shard_path);
        GgufFile g = base;
        for (const auto &rt : raws) {
            GgufTensor t = shard_g.tensors.at(rt.name);
            t.file = shard_path;
            g.tensors.at(rt.name) = std::move(t);
        }
        // Layer 0 (MXFP4/MXFP4/MXFP4 at H=256, F=256, E=4 -> 3 MiB F32 > 1 MiB) MUST be banked in reference_quant=true!
        const Ds41TargetVram tv = ds41_target_vram_bytes(g, cfg, ctx, /*reference_quant=*/true);
        check(tv.routed_expert_bytes > 0, std::string(label) + ": banked routed_expert_bytes > 0");

        std::vector<uint32_t> prompt(80);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t((i * 5 + 3) % uint32_t(cfg.vocab));

        // 1) CPU reference (Reference FP8/FP4 activation quantization)
        Ds41CpuRef ref(g, cfg, Ds41ActQuant::Reference);
        std::vector<float> ref_lg;
        for (uint32_t tok : prompt) ref_lg = ref.step(tok);

        // 2) CUDA chunked prefill (pf_window=0), full banks
        auto eng_chunk = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
        ds41_set_prefill_window(*eng_chunk, 0);
        eng_chunk->set_ignore_eos(true);
        eng_chunk->spec_begin(prompt, 5, -1);
        std::vector<float> lg_chunk;
        check(eng_chunk->first_logits(lg_chunk), std::string(label) + ": chunked first_logits");
        while (eng_chunk->spec_advance()) {}
        const auto tok_chunk = eng_chunk->spec_finish(nullptr);

        // 3) CUDA layer-major prefill (pf_window=128), full banks
        auto eng_lm = make_ds41_engine(g, cfg, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
        ds41_set_prefill_window(*eng_lm, 128);
        eng_lm->set_ignore_eos(true);
        eng_lm->spec_begin(prompt, 5, -1);
        std::vector<float> lg_lm;
        check(eng_lm->first_logits(lg_lm), std::string(label) + ": layer-major first_logits");
        while (eng_lm->spec_advance()) {}
        const auto tok_lm = eng_lm->spec_finish(nullptr);

        // 4) CUDA bounded banks (budget = K slots/layer -> forces continuous evictions + misses)
        const size_t tight_budget = size_t(tv.routed_expert_bytes / uint64_t(E)) * size_t(cfg.n_experts_used) +
                                    size_t(cfg.n_layer) * kExpertBankMaxPadding;
        auto eng_evict = make_ds41_engine(g, cfg, ctx, range, {}, tight_budget, /*reference_quant=*/true, 0, nullptr, false);
        ds41_set_prefill_window(*eng_evict, 128);
        eng_evict->set_ignore_eos(true);
        eng_evict->spec_begin(prompt, 5, -1);
        std::vector<float> lg_evict;
        check(eng_evict->first_logits(lg_evict), std::string(label) + ": bounded-bank first_logits");
        while (eng_evict->spec_advance()) {}
        const auto tok_evict = eng_evict->spec_finish(nullptr);

        float max_ref = 0.f, diff_ref_chunk = 0.f, diff_chunk_lm = 0.f, diff_lm_evict = 0.f;
        for (size_t v = 0; v < ref_lg.size(); ++v) {
            check(std::isfinite(lg_chunk[v]) && std::isfinite(lg_lm[v]) && std::isfinite(lg_evict[v]),
                  std::string(label) + ": logits finite");
            max_ref = std::max(max_ref, std::fabs(ref_lg[v]));
            diff_ref_chunk = std::max(diff_ref_chunk, std::fabs(ref_lg[v] - lg_chunk[v]));
            diff_chunk_lm = std::max(diff_chunk_lm, std::fabs(lg_chunk[v] - lg_lm[v]));
            diff_lm_evict = std::max(diff_lm_evict, std::fabs(lg_lm[v] - lg_evict[v]));
        }
        const int arg_ref = int(std::max_element(ref_lg.begin(), ref_lg.end()) - ref_lg.begin());
        const int arg_chunk = int(std::max_element(lg_chunk.begin(), lg_chunk.end()) - lg_chunk.begin());
        const int arg_lm = int(std::max_element(lg_lm.begin(), lg_lm.end()) - lg_lm.begin());
        std::fprintf(stderr, "ds41 mixed GGUF (%s): max_ref=%.3g ref-vs-chunk=%.4g chunk-vs-lm=%.4g lm-vs-evict=%.4g arg=(%d,%d,%d)\n",
                     label, max_ref, diff_ref_chunk, diff_chunk_lm, diff_lm_evict, arg_ref, arg_chunk, arg_lm);
        check(diff_ref_chunk < 0.10f, std::string(label) + ": CPU ref vs CUDA chunked parity");
        check(diff_chunk_lm < 0.10f, std::string(label) + ": CUDA chunked vs layer-major parity");
        check(arg_ref == arg_chunk && arg_chunk == arg_lm, std::string(label) + ": greedy first token agrees");
        check(diff_lm_evict < 1e-4f && tok_evict == tok_lm,
              std::string(label) + ": bounded-bank eviction matches full-bank layer-major");
        check(tok_chunk == tok_lm, std::string(label) + ": chunked vs layer-major generated tokens match");
    };

    // Suite A: exact UD-Q2_K_XL mix (banked all-MXFP4 + IQ3_XXS/MXFP4 + IQ2_S/IQ3_S + IQ2_XS/Q2_K + Q3..Q6_K + IQ4_XS + Q8_0).
    const uint32_t mix_a[6][3] = {
        {GGML_MXFP4, GGML_MXFP4, GGML_MXFP4},
        {GGML_IQ3_XXS, GGML_IQ3_XXS, GGML_MXFP4},
        {GGML_IQ2_S, GGML_IQ2_S, GGML_IQ3_S},
        {GGML_IQ2_XS, GGML_IQ2_XS, GGML_Q2_K},
        {GGML_Q3_K, GGML_Q4_K, GGML_Q5_K},
        {GGML_Q6_K, GGML_IQ4_XS, GGML_Q8_0},
    };
    run_mix("UD-Q2_K_XL+Kquants", mix_a);

    // Suite B: remaining GGUF expert types (IQ4_NL, IQ1_M, IQ1_S, IQ2_XXS) + mixed F32/MXFP4 layers.
    const uint32_t mix_b[6][3] = {
        {GGML_IQ4_NL, GGML_IQ4_NL, GGML_IQ4_NL},
        {GGML_IQ1_M, GGML_IQ1_M, GGML_IQ1_S},
        {GGML_IQ2_XXS, GGML_IQ2_S, GGML_IQ3_S},
        {GGML_IQ3_XXS, GGML_Q2_K, GGML_Q3_K},
        {GGML_MXFP4, GGML_F32, GGML_MXFP4},
        {GGML_F32, GGML_MXFP4, GGML_F32},
    };
    run_mix("IQ4_NL+IQ1_M+mixedF32", mix_b);

    std::puts("ds41 test: mixed GGUF routed-expert parity OK");
}

std::string write_synth_exl3_target_folder(const std::string &parent_dir, bool graph_eligible = false,
                                           uint64_t experts_override = 0, const char *sub_tag = nullptr,
                                           bool heavy_pre_dq = false) {
    namespace fs = std::filesystem;
    using ST = tqllm_test::SafetensorEntry;
    const std::string name = sub_tag ? std::string(sub_tag)
                                     : (graph_eligible ? "synth-ds41-exl3-graph" : "synth-ds41-exl3");
    const fs::path dir = fs::path(parent_dir) / name;
    fs::remove_all(dir);
    fs::create_directories(dir);

    const uint64_t L = heavy_pre_dq ? 1 : (graph_eligible ? 2 : 4);
    const uint64_t H = heavy_pre_dq ? 1024 : 128;
    const uint64_t F = heavy_pre_dq ? 1024 : 128;
    const uint64_t V = 128;
    const uint64_t qr = heavy_pre_dq ? 384 : 128;
    const uint64_t og = 2, orank = 128, hc = 4, edim = 32;
    const uint64_t nh = (heavy_pre_dq || graph_eligible) ? 16 : 8;
    const uint64_t D = (heavy_pre_dq || graph_eligible) ? 512 : 32;
    const uint64_t rd = (heavy_pre_dq || graph_eligible) ? 64 : 8;
    const uint64_t E = experts_override ? experts_override : ((heavy_pre_dq ? 2 : (graph_eligible ? 4 : 8)));
    const uint64_t ih = heavy_pre_dq ? 16 : (graph_eligible ? 32 : 4);
    const uint64_t idim = heavy_pre_dq ? 64 : (graph_eligible ? 128 : 32);
    const uint64_t swa_w = (heavy_pre_dq || graph_eligible) ? 128 : 32;
    const uint64_t idx_topk = (heavy_pre_dq || graph_eligible) ? 16 : 8;
    const uint64_t cblk = (heavy_pre_dq || graph_eligible) ? 8 : 4;
    const uint64_t max_pos = heavy_pre_dq ? 16384 : 4096;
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
            << R"(,"n_routed_experts":)" << E << R"(,"num_experts_per_tok":2,"n_shared_experts":1)"
            << R"(,"moe_intermediate_size":)" << F << R"(,"routed_scaling_factor":1.0,"norm_topk_prob":true,"swiglu_limit":10.0)"
            << R"(,"index_n_heads":)" << ih << R"(,"index_head_dim":)" << idim
            << R"(,"index_topk":)" << idx_topk << R"(,"candidate_block_size":)" << cblk
            << R"(,"candidate_topk_blocks":8,"candidate_source_layer_id":0)"
            << (heavy_pre_dq ? R"(,"compress_ratios":[2],"kv_source_layer_ids":[0],"index_source_layer_ids":[0])"
                             : (graph_eligible ? R"(,"compress_ratios":[2,0],"kv_source_layer_ids":[0],"index_source_layer_ids":[0])"
                                               : R"(,"compress_ratios":[2,0,2,0],"kv_source_layer_ids":[0,2],"index_source_layer_ids":[0,2])"))
            << (heavy_pre_dq ? R"(,"engram_layer_ids":[])" : R"(,"engram_layer_ids":[1])")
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
            tqllm_test::add_rand_trellis(ts, p + "attn.wo_a.slice." + std::to_string(gr), (nh * D) / og, orank, s0 + 10 + uint32_t(gr));
        tqllm_test::add_rand_trellis(ts, p + "attn.wo_b", og * orank, H, s0 + 15);
        for (const char * k : {"attn", "ffn"}) {
            const uint64_t mix = (2 + hc) * hc;
            const uint32_t ks = s0 + (std::strcmp(k, "attn") == 0 ? 20u : 25u);
            ts[p + "hc_" + k + "_fn"] = {"F32", {mix, hc * H}, tqllm_test::f32_rand_bytes(mix * hc * H, ks, 0.02f)};
            ts[p + "hc_" + k + "_base"] = {"F32", {mix}, tqllm_test::f32_rand_bytes(mix, ks + 1, 0.05f)};
            ts[p + "hc_" + k + "_scale"] = {"F32", {3}, tqllm_test::f32_rand_bytes(3, ks + 2, 0.02f, 0.1f)};
        }
        if (l == 0 || l == 2) {
            ts[p + "attn.compressor.wkv.weight"] = {"F16", {D, H}, tqllm_test::f16_rand_bytes(D * H, s0 + 30, 0.1f)};
            ts[p + "attn.compressor.norm.weight"] = {"BF16", {D}, tqllm_test::bf16_rand_bytes(D, s0 + 31, 0.05f, 1.0f)};
            ts[p + "attn.compressor.wgate.weight"] = {"F16", {D, H}, tqllm_test::f16_rand_bytes(D * H, s0 + 32, 0.1f)};
            ts[p + "attn.indexer.wk.weight"] = {"F16", {idim, D}, tqllm_test::f16_rand_bytes(idim * D, s0 + 33, 0.1f)};
            ts[p + "attn.indexer.k_norm.weight"] = {"BF16", {idim}, tqllm_test::bf16_rand_bytes(idim, s0 + 34, 0.05f, 1.0f)};
            tqllm_test::add_rand_trellis(ts, p + "attn.indexer.wq_b", qr, ih * idim, s0 + 35);
            ts[p + "attn.indexer.weights_proj.weight"] = {"F16", {ih, H}, tqllm_test::f16_rand_bytes(ih * H, s0 + 36, 0.1f)};
        }
        if (l == 1) {
            ts[p + "engram.wkv.weight"] = {"F16", {H * (hc + 1), 4 * edim}, tqllm_test::f16_rand_bytes(H * (hc + 1) * 4 * edim, s0 + 40, 0.08f)};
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
    if (heavy_pre_dq) return dir.string();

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

void attach_exl3_host_tier_cpu(Ds41Cuda &ds, const GgufFile &g, const Ds41Config &cfg, size_t blocks_per_layer,
                               int readers, bool freq_admit, bool alloc_scr_ids, std::atomic<uint64_t> *disk_reads = nullptr) {
    const size_t slot_b = ds.max_layer_slot_bytes, tier_blocks = size_t(cfg.n_layer) * blocks_per_layer;
    char *tm = nullptr;
    struct PinFree { char **p; ~PinFree() { if (p && *p) cudaFreeHost(*p); } } guard{&tm};
    ds41_check(cudaMallocHost(reinterpret_cast<void **>(&tm), tier_blocks * slot_b), "allocating HostExpertTier memory");
    static const char *kP[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    auto load_fn = [&g, disk_reads, pp = slot_b / 3u](int l, int e, char *dst) {
        if (disk_reads) ++(*disk_reads);
        const std::string pref = "blk." + std::to_string(l) + ".";
        for (int p = 0; p < 3; ++p) g.tensors.at(pref + kP[p]).read_slice_body(uint64_t(e), dst + size_t(p) * pp, pp, false);
    };
    ds.host_tier = std::make_unique<HostExpertTier>(cfg.n_layer, cfg.n_experts, ds.layer_slot_bytes, nullptr, 0,
                                                    load_fn, readers, tier_blocks * slot_b, 1);
    ds.host_tier->attach(0, tm); tm = nullptr;  // owned by Ds41Cuda::~Ds41Cuda() via free_host_tier_chunk()
    if (freq_admit) ds.host_tier->set_frequency_admission(true);
    ds.bank->set_host_tier(ds.host_tier.get(), /*prefetch=*/false, /*copy_back=*/false, /*scan_bypass=*/true);
    ds.host_tier_enabled_in_bank = true;
    const size_t mt = size_t(std::min(ds.chunk, HostTierCpuExec::kMaxTokens)), ma = mt * size_t(cfg.n_experts_used);
    ds.pinned_cpu_x = ds.alloc_host<__half>(mt * size_t(cfg.hidden));
    ds.pinned_cpu_out = ds.alloc_host<uint16_t>(ma * size_t(cfg.hidden));
    ds.pinned_cpu_asg = ds.alloc_host<int>(ma);
    if (alloc_scr_ids) {
        ds.pinned_scr_ids = ds.alloc_host<int>(Ds41Cuda::kDs41ScrIdsCap);
        ds.dev_scr_ids = ds.alloc<int>(Ds41Cuda::kDs41ScrIdsCap);
    }
    ds.cpu_out_dev_b = ds.alloc<__nv_bfloat16>(ma * size_t(cfg.hidden));
    ds.cpu_asg_dev_ids = ds.alloc<int>(ma);
    ds.cpu_x_f32.resize(mt * size_t(cfg.hidden));
    ds.cpu_exec = std::make_unique<HostTierCpuExec>(cfg.hidden, cfg.ff_exp, 2);
    ds.layer_cpu_desc.resize(size_t(cfg.n_layer));
    ds.layer_cpu_eligible.assign(size_t(cfg.n_layer), 1u);
    ds.layer_cpu_cost.assign(size_t(cfg.n_layer), HostTierCpuTiming{0.0001, 0.00001, 4});
    for (int l = 0; l < cfg.n_layer; ++l) {
        auto &d = ds.layer_cpu_desc[size_t(l)];
        d.gate_type = d.up_type = d.down_type = GGML_X3;
        d.swiglu_limit = cfg.swiglu_clamp_exp[l];
        d.piece[0] = d.piece[2] = d.piece[4] = slot_b / 3u;
    }
    ds.pcie_h2d_gbps = 4.0; ds.host_ddr_gbps = 50.0; ds.disk_gbps = 4.0; ds.cpu_lane_calibrated = true;
}

void test_exl3_target_end_to_end(const std::string &parent_dir) {
    if (!device_caps(0).mma_m16n8) return;
    const std::string exl3_dir = write_synth_exl3_target_folder(parent_dir);
    const GgufFile g = gguf_open(exl3_dir);
    const Ds41Config cfg = ds41_parse_config(g);
    ds41_validate_schema(g, cfg);

    const uint32_t ctx = 512, V = uint32_t(cfg.vocab);
    std::vector<uint32_t> short_p(20), long_p(140);
    for (size_t i = 0; i < short_p.size(); ++i) short_p[i] = uint32_t((i * 5 + 3) % V);
    for (size_t i = 0; i < long_p.size(); ++i) long_p[i] = uint32_t((i * 7 + (i / 13) * 3 + 3) % V);

    // 1) Model registry loads HF EXL3 folder directly; short chunked prefill + layer-major prefill + prefix reuse.
    EngineOptions opt;
    opt.fit = false;
    Model full(exl3_dir, "", ctx, 1, opt);
    full.set_ignore_eos(true);
    const auto tok_short = full.generate_spec(short_p, 8, -1, nullptr);
    const auto tok_long = full.generate_spec(long_p, 8, -1, nullptr);
    check(tok_short.size() == 8 && tok_long.size() == 8, "1-GPU EXL3 target generates full output");

    // Prefix reuse + SuffixCopy verify/commit on EXL3 target must match baseline token-for-token.
    std::vector<uint32_t> turn2 = long_p;
    std::vector<uint32_t> t2_off;
    if (tok_long.size() >= 5) {
        turn2.insert(turn2.end(), tok_long.begin(), tok_long.begin() + 4);
        turn2.push_back((tok_long[4] + 1) % V);
        t2_off = full.generate_spec(turn2, 6, -1, nullptr);
        full.spec_abort(0);
        const auto t2_on = full.generate_spec(turn2, 6, 4, nullptr);
        check(t2_on == t2_off, "1-GPU EXL3 target prefix reuse + verify matches baseline");
    }

    // 2) Bounded partial expert bank (exact 4/8 slots, forces eviction during prefill + decode) matches full bank.
    {
        const auto &gt = g.tensors.at("blk.0.ffn_gate_exps.weight");
        const size_t per_exp_layer = 3 * (size_t(gt.bytes / gt.ne[2]) - sizeof(X3Record));
        const size_t cap4_budget = size_t(cfg.n_layer) * 4 * per_exp_layer;
        auto bounded = make_ds41_engine(g, cfg, ctx, {0, uint32_t(cfg.n_layer)}, {}, cap4_budget, true, 0);
        bounded->set_ignore_eos(true);
        const auto b_short = bounded->generate_spec(short_p, 8, -1, nullptr);
        const auto b_long = bounded->generate_spec(long_p, 8, -1, nullptr);
        for (int l = 0; l < cfg.n_layer; ++l)
            check(ds41_bank_capacity(*bounded, l) == 4, "EXL3 bounded engine allocates exact 4/8 partial bank slots");
        check(b_short == tok_short && b_long == tok_long,
              "1-GPU EXL3 partial-bank (evictions) matches full-bank token-for-token");
    }

    // 3) 2-GPU split parity on EXL3 target (exercises per-device X3 scratch + sliced OA + streamed banks).
    int devices = 0;
    if (cudaGetDeviceCount(&devices) == cudaSuccess && devices >= 2 && device_caps(1).mma_m16n8) {
        const int port = 16200 + int(os::process_id() % 3000);
        auto open_split = [&](int id) {
            EngineOptions sopt;
            sopt.split_layers = true;
            sopt.tp_world = 2;
            sopt.tp_rank = id;
            sopt.tp_peer = "127.0.0.1";
            sopt.tp_port = port;
            sopt.fit = false;
            sopt.prompt_cache = true;
            sopt.prompt_cache_set = true;
            const auto st = cudaSetDevice(id);
            if (st != cudaSuccess) throw std::runtime_error(cudaGetErrorString(st));
            return std::make_unique<Model>(exl3_dir, "", ctx, 1, sopt);
        };
        auto peer = std::async(std::launch::async, [&] {
            auto m1 = open_split(1);
            m1->follow();
        });
        {
            auto m0 = open_split(0);
            m0->set_ignore_eos(true);
            const auto s_short = m0->generate_spec(short_p, 8, -1, nullptr);
            const auto s_long = m0->generate_spec(long_p, 8, 4, nullptr);
            check(s_short == tok_short && s_long == tok_long,
                  "2-GPU auto-split EXL3 target matches 1-GPU token-for-token (short + layer-major + verify)");
            if (!t2_off.empty()) {
                const auto s_t2 = m0->generate_spec(turn2, 6, 4, nullptr);
                check(s_t2 == t2_off, "2-GPU auto-split EXL3 target prefix reuse matches 1-GPU");
            }
        }
        peer.get();
        std::puts("ds41 test: 2-GPU EXL3 target parity OK");
    }
    std::filesystem::remove_all(exl3_dir);

    // 4) Graph-eligible EXL3 target (head_dim=512, n_heads=16, idx=32x128 B8): captured decode graphs (incl. bank
    //    rebuild / moe_hit recapture) match eager bit-for-bit on tokens and logits.
    {
        const std::string gdir = write_synth_exl3_target_folder(parent_dir, /*graph_eligible=*/true);
        const GgufFile gg = gguf_open(gdir);
        const Ds41Config gcfg = ds41_parse_config(gg);
        ds41_validate_schema(gg, gcfg);
        const uint32_t gctx = 512, gV = uint32_t(gcfg.vocab);
        std::vector<uint32_t> gp(140);
        for (size_t i = 0; i < gp.size(); ++i) gp[i] = uint32_t((i * 7 + (i / 11) * 5 + 3) % gV);
        auto run_g = [&](bool disable_graphs, bool drop_bank_mid, std::vector<float> &out_logits) {
            auto eng = make_ds41_engine(gg, gcfg, gctx, {0, uint32_t(gcfg.n_layer)}, {}, 0, /*reference_quant=*/true,
                                        0, nullptr, false);
            eng->set_ignore_eos(true);
            auto &ds = static_cast<Ds41Cuda &>(*eng);
            if (disable_graphs) ds.set_decode_graphs_disabled(true);
            ds.spec_begin(gp, 1, 0);
            uint32_t cur = ds.spec_tokens(0).at(0);
            std::vector<uint32_t> toks = {cur};
            for (int s = 0; s < 6; ++s) {
                if (drop_bank_mid && s == 3 && ds.bank) {
                    ds.synchronize();
                    ds.bank->release_bank(0);
                }
                cur = ds.step(cur, uint32_t(gp.size()) + uint32_t(s), true, nullptr);
                toks.push_back(cur);
            }
            if (!disable_graphs) {
                const auto &dg0 = ds.decode_graphs.at(0);
                check(dg0.pre[0] && dg0.pre[1] && dg0.moe_hit,
                      "EXL3 graph-eligible decode captured merged pre[0], pre[1], and moe_hit graphs");
            }
            out_logits.resize(size_t(gV));
            ds41_check(cudaMemcpy(out_logits.data(), eng->logits(), size_t(gV) * sizeof(float), cudaMemcpyDeviceToHost),
                       "reading EXL3 decode graph logits");
            return toks;
        };
        std::vector<float> lg_eager, lg_graph;
        const auto tg_eager = run_g(true, false, lg_eager);
        const auto tg_graph = run_g(false, true, lg_graph);
        check(tg_graph == tg_eager && std::memcmp(lg_graph.data(), lg_eager.data(), size_t(gV) * sizeof(float)) == 0,
              "EXL3 graphed decode matches eager bitwise across parity flip and bank rebuild");
        std::filesystem::remove_all(gdir);
    }

    // 4b) Graph-eligible EXL3 partial-VRAM + HostTier CPU lane: verifies decoupled route_ev / cpu_x_ev
    //     (cudaEventRecordExternal inside merged pre+shared graphs with mhc_stream fork/join) across both
    //     n=1 decode and n=3 verify (capture + replay + dynamic bit-2 toggle), matching eager bitwise.
    {
        const std::string cdir = write_synth_exl3_target_folder(parent_dir, /*graph_eligible=*/true,
                                                                /*experts_override=*/8, "synth-ds41-exl3-graph-cpu");
        const GgufFile cg = gguf_open(cdir);
        const Ds41Config ccfg = ds41_parse_config(cg);
        ds41_validate_schema(cg, ccfg);
        const uint32_t cctx = 512, cV = uint32_t(ccfg.vocab);
        std::vector<uint32_t> cp(140);
        for (size_t i = 0; i < cp.size(); ++i) cp[i] = uint32_t((i * 7 + (i / 11) * 5 + 3) % cV);
        const auto &gt = cg.tensors.at("blk.0.ffn_gate_exps.weight");
        const size_t cap2_budget = size_t(ccfg.n_layer) * 2u * 3u * (size_t(gt.bytes / gt.ne[2]) - sizeof(X3Record));
        std::vector<int> all_e(size_t(ccfg.n_experts));
        std::iota(all_e.begin(), all_e.end(), 0);
        auto run_cpu_g = [&](bool disable_graphs, std::vector<float> &out_logits, std::vector<float> &out_vlogits) {
            HostTierCpuExec::StageProf cpu_prof{};
            auto eng = make_ds41_engine(cg, ccfg, cctx, {0, uint32_t(ccfg.n_layer)}, {}, cap2_budget, true, 0, nullptr, false);
            eng->set_ignore_eos(true);
            auto &ds = static_cast<Ds41Cuda &>(*eng);
            attach_exl3_host_tier_cpu(ds, cg, ccfg, size_t(ccfg.n_experts), 1, false, false);
            for (int l = 0; l < ccfg.n_layer; ++l) {
                HostExpertTier::CpuLaneFetch f;
                ds.bank->begin_cpu_lane_fetch(l, all_e, f, false);
                ds.bank->finish_cpu_lane_fetch(f);
                ds.bank->release_host_tier_pins();
            }
            ds.cpu_exec->set_stage_prof(&cpu_prof);
            if (disable_graphs) ds.set_decode_graphs_disabled(true);
            ds.spec_begin(cp, 1, 0);
            uint32_t cur = ds.spec_tokens(0).at(0), pos = uint32_t(cp.size());
            std::vector<uint32_t> toks = {cur};
            cpu_prof = {};
            for (int s = 0; s < 4; ++s) {
                cur = ds.step(uint32_t((cur + uint32_t(s * 5)) % cV), pos++, true, nullptr);
                (void)ds.bank->quiesce_drip_noexcept();
                toks.push_back(cur);
            }
            check(cpu_prof.s1_up_ms > 0.0, "EXL3 graphed CPU-lane decode executed run_moe_cpu_lane -> cpu_x_ev");
            cpu_prof = {};
            for (int vi = 0; vi < 4; ++vi) {
                uint32_t vb[3] = {cur, uint32_t((cur + 3u + uint32_t(vi * 5)) % cV),
                                  uint32_t((cur + 7u + uint32_t(vi * 7)) % cV)}, vn[3] = {};
                ds.forward_verify(vb, int(pos), 3, vn, false);
                if (vi == 3) {
                    out_vlogits.resize(3u * size_t(cV));
                    ds41_check(cudaMemcpy(out_vlogits.data(), eng->verify_logits(), out_vlogits.size() * sizeof(float),
                                          cudaMemcpyDeviceToHost), "reading EXL3 graph CPU-lane verify logits");
                }
                ds.commit_verify(1);
                (void)ds.bank->quiesce_drip_noexcept();
                cur = vn[0]; ++pos; toks.insert(toks.end(), vn, vn + 3);
            }
            check(cpu_prof.s1_up_ms > 0.0, "EXL3 graphed CPU-lane verify(3) executed run_moe_cpu_lane -> cpu_x_ev");
            out_logits.resize(size_t(cV));
            ds41_check(cudaMemcpy(out_logits.data(), eng->logits(), size_t(cV) * sizeof(float), cudaMemcpyDeviceToHost),
                       "reading EXL3 graph CPU-lane logits");
            if (!disable_graphs) {
                const auto &dg0 = ds.decode_graphs.at(0);
                const auto &vg1 = dg0.verify[1];
                constexpr uint64_t kCpuBit = Ds41Cuda::kPreGraphKeyCopyCpuX;
                check(dg0.pre[0] && dg0.pre[1] && (dg0.pre[0].key() & kCpuBit) && (dg0.pre[1].key() & kCpuBit),
                      "EXL3 graphed CPU-lane decode captured merged pre[0/1] with copy_cpu_x bit");
                check(vg1.pre[0] && vg1.pre[1] && (vg1.pre[0].key() & kCpuBit) && (vg1.pre[1].key() & kCpuBit),
                      "EXL3 graphed CPU-lane verify(3) captured & replayed merged pre[0/1] with copy_cpu_x bit");
                const int p_off = int(pos & 1u);
                ds.layer_cpu_eligible[0] = 0u;
                (void)ds.step(cur, pos++, true, nullptr);
                check(dg0.pre[p_off].live() && (dg0.pre[p_off].key() & kCpuBit) == 0,
                      "EXL3 graphed decode recaptures pre without copy_cpu_x when CPU lane disables");
                ds.layer_cpu_eligible[0] = 1u;
                (void)ds.step(cur, pos++, true, nullptr); (void)ds.step(cur, pos++, true, nullptr);
                check(dg0.pre[p_off].live() && (dg0.pre[p_off].key() & kCpuBit) != 0,
                      "EXL3 graphed decode recaptures pre with copy_cpu_x when CPU lane re-enables");
            }
            ds.cpu_exec->set_stage_prof(nullptr);
            return toks;
        };
        std::vector<float> lc_eager, lc_graph, vlc_eager, vlc_graph;
        const auto tc_eager = run_cpu_g(true, lc_eager, vlc_eager);
        const auto tc_graph = run_cpu_g(false, lc_graph, vlc_graph);
        check(tc_graph == tc_eager &&
                  std::memcmp(lc_graph.data(), lc_eager.data(), size_t(cV) * sizeof(float)) == 0 &&
                  std::memcmp(vlc_graph.data(), vlc_eager.data(), vlc_eager.size() * sizeof(float)) == 0,
              "EXL3 graphed decode + verify(3) with decoupled route_ev/cpu_x_ev matches eager bitwise");
        std::filesystem::remove_all(cdir);
    }
}

void test_exl3_prefill_3stage_pipeline(const std::string &parent_dir) {
    if (!device_caps(0).mma_m16n8) return;
    const std::string pdir = write_synth_exl3_target_folder(parent_dir, /*graph_eligible=*/false,
                                                            /*experts_override=*/16, "synth-ds41-exl3-pipe");
    const GgufFile g = gguf_open(pdir);
    const Ds41Config cfg = ds41_parse_config(g);
    ds41_validate_schema(g, cfg);
    const uint32_t ctx = 512, V = uint32_t(cfg.vocab);
    std::vector<uint32_t> p1(136), p2(136);
    for (size_t i = 0; i < p1.size(); ++i) {
        p1[i] = (i + 8 < p1.size()) ? uint32_t((i * 7 + (i / 13) * 3 + 3) % V) : uint32_t(1 % V);
        p2[i] = (i + 8 < p2.size()) ? uint32_t((i * 11 + (i / 9) * 5 + 4) % V) : uint32_t(2 % V);
    }

    // Full-bank reference for p1 and p2.
    std::vector<uint32_t> ref_tok1, ref_tok2;
    {
        auto ref = make_ds41_engine(g, cfg, ctx, {0, uint32_t(cfg.n_layer)}, {}, 0, /*reference_quant=*/true, 0);
        ref->set_ignore_eos(true);
        ref_tok1 = ref->generate_spec(p1, 8, -1, nullptr);
        ref->spec_abort(0);
        ref_tok2 = ref->generate_spec(p2, 8, -1, nullptr);
    }

    // Bounded partial bank (4/16 slots) + HostExpertTier (8 blocks/layer -> RAM hits + NVMe misses) +
    // 8-slot transient scratch (> 4 bank slots, testing max_slots sizing) + 5-slot persistent NVMe ring
    // (3 balanced waves per cold layer, testing slot 0 -> 1 -> 0 wrap-around & copied fencing) + CPU lane.
    const auto &gt = g.tensors.at("blk.0.ffn_gate_exps.weight");
    const size_t per_exp_layer = 3u * (size_t(gt.bytes / gt.ne[2]) - sizeof(X3Record));
    const size_t cap4_budget = size_t(cfg.n_layer) * 4u * per_exp_layer;
    std::atomic<uint64_t> disk_reads{0};
    {
        auto eng = make_ds41_engine(g, cfg, ctx, {0, uint32_t(cfg.n_layer)}, {}, cap4_budget,
                                    /*reference_quant=*/true, 0);
        eng->set_ignore_eos(true);
        auto &ds = static_cast<Ds41Cuda &>(*eng);
        for (int l = 0; l < cfg.n_layer; ++l) {
            check(ds.bank->has_layout(l) && !ds.bank->bank_ready(l),
                  "EXL3 3-stage pipe: setup_experts probed layout with zero VRAM bank allocated");
        }
        const size_t slot_b = ds.max_layer_slot_bytes;
        attach_exl3_host_tier_cpu(ds, g, cfg, /*blocks_per_layer=*/8u, /*readers=*/2,
                                  /*freq_admit=*/true, /*alloc_scr_ids=*/true, &disk_reads);
        const size_t scr_b = ds.bank->init_transient_scratch(8, slot_b);
        check(scr_b > 0 && ds.bank->transient_scratch_slots() == 8,
              "EXL3 3-stage pipe: initialized 8-slot transient scratch (> 4 bank slots)");
        check(ds.pf_nvme_ring.try_ensure(5, slot_b, 0, size_t(1) << 30) && ds.pf_nvme_ring.holds(4, slot_b),
              "EXL3 3-stage pipe: allocated 5-slot persistent NVMe staging ring");

        // 1) Cold first-turn 3-stage pipeline (hot VRAM stream fill + 3 NVMe waves, disjoint VRAM/HostTier).
        //    YOCO prunes the final layer (l=3 > cut_layer=2) down to n_out=1 token (2 routed experts), so
        //    layers 0..2 fill the full HostTier share with zero VRAM duplicates, while layer 3 stays live-empty
        //    (`layer_live_resident == 0`; its 2 `vram_lot` blocks stay marked Released until a later wave reuses them).
        int cold_pf_overlap = -1;
        int cold_pf_min_live = -1;
        int cold_pf_last_live = -1;
        eng->set_first_token_hook([&] {
            cold_pf_overlap = 0;
            cold_pf_min_live = INT_MAX;
            for (int l = 0; l < cfg.n_layer - 1; ++l) {
                cold_pf_min_live = std::min(cold_pf_min_live, ds.host_tier->layer_live_resident(l));
                for (int e = 0; e < cfg.n_experts; ++e) {
                    if (ds.bank->resident(l, e) && ds.host_tier->peek(l, e) >= 0) ++cold_pf_overlap;
                }
            }
            cold_pf_last_live = ds.host_tier->layer_live_resident(cfg.n_layer - 1);
        });
        const auto got1 = eng->generate_spec(p1, 8, -1, nullptr);
        eng->set_first_token_hook({});
        check(got1 == ref_tok1, "EXL3 3-stage pipe: cold first-turn matches full-bank token-for-token");
        check(disk_reads.load() > 0 && ds.host_tier->stats().loads > 0 && ds.host_tier->stats().stream_reads > 0,
              "EXL3 3-stage pipe: cold turn populated HostExpertTier and streamed overflow via NVMe ring");
        check(ds.pf_nvme_ring.buf[0].copied.created() && ds.pf_nvme_ring.buf[1].copied.created(),
              "EXL3 3-stage pipe: cold turn fenced both NVMe ring buffers through 3-stage waves");
        // Where the GPU reads host memory directly (GB10) the engine never attaches a host tier, and an attached one is
        // not told to give up the blocks the bank copied: only a PCIe card keeps the two apart.
        int coherent = 0;
        if (cudaDeviceGetAttribute(&coherent, cudaDevAttrPageableMemoryAccessUsesHostPageTables, 0) != cudaSuccess) coherent = 0;
        check(cold_pf_min_live == ds.host_tier->layer_blocks_share(0) && cold_pf_last_live == 0,
              "EXL3 3-stage pipe: cold prefill fills full HostTier share on layers <= cut and YOCO-prunes last layer");
        check(coherent != 0 || cold_pf_overlap == 0,
              "EXL3 3-stage pipe: cold prefill leaves zero VRAM duplicates in HostTier");

        // 2) Warm second-turn 3-stage pipeline (VRAM hits + HostTier RAM scratch + CPU lane + NVMe misses).
        eng->spec_abort(0);
        ds.pf_work.reset();
        bool warm_cpu_ran = false;
        eng->set_first_token_hook([&] { warm_cpu_ran = ds.pf_work && ds.pf_work->cpu_out.copied.created(); });
        const auto got2 = eng->generate_spec(p2, 8, -1, nullptr);
        eng->set_first_token_hook({});
        check(got2 == ref_tok2, "EXL3 3-stage pipe: warm second-turn matches full-bank token-for-token");
        check(ds.host_tier->index_stats().hits > 0 && warm_cpu_ran,
              "EXL3 3-stage pipe: warm turn hit HostExpertTier RAM and executed CPU lane");

        // 3) Borrowed-layer 3-stage pipeline: uses probed saved layout on transient scratch (zero temp banks).
        eng->spec_abort(0);
        ds.pf_work.reset();
        ds41_force_prefill_borrow(*eng, true, 2);
        const uint64_t builds_before = ds.bank->stats().bank_builds;
        uint64_t builds_at_first_tok = UINT64_MAX;
        int ready_at_first_tok = -1;
        bool borrow_cpu_ran = false;
        eng->set_first_token_hook([&] {
            ready_at_first_tok = 0;
            for (int l = 0; l < cfg.n_layer; ++l)
                if (ds.bank->bank_ready(l)) ++ready_at_first_tok;
            builds_at_first_tok = ds.bank->stats().bank_builds;
            borrow_cpu_ran = ds.pf_work && ds.pf_work->cpu_out.copied.created();
        });
        const auto got_borrow = eng->generate_spec(p1, 8, -1, nullptr);
        eng->set_first_token_hook({});
        check(ready_at_first_tok == 0 && builds_at_first_tok == builds_before && borrow_cpu_ran,
              "EXL3 3-stage pipe: borrowed prefill streamed via probed scratch + CPU lane with zero temp banks");
        check(got_borrow == ref_tok1, "EXL3 3-stage pipe: borrowed prefill matches full-bank token-for-token");

        // 4) Mid-wave cancellation at consecutive check points leaves ring, scratch, and tier healthy.
        for (int k = 1; k <= 8; ++k) {
            eng->spec_abort(0);
            ds41_force_prefill_borrow(*eng, (k % 2) == 0, 2);
            int seen = 0;
            bool cancelled = false;
            try {
                PrefillCancellation cancel([&] { return ++seen == k; });
                (void)eng->generate_spec(p1, 4, -1, nullptr);
            } catch (const PrefillCancelled &) {
                cancelled = true;
            }
            check(cancelled, "EXL3 3-stage pipe: cancellation stopped prefill at check " + std::to_string(k));
        }
        eng->spec_abort(0);
        ds41_force_prefill_borrow(*eng, false, 0);
        const auto got_after = eng->generate_spec(p1, 8, -1, nullptr);
        check(got_after == ref_tok1, "EXL3 3-stage pipe: post-cancel request matches full-bank token-for-token");

        // 5) Multi-token verify (n=5) through run_moe_cpu_lane: exercises X3 can_dedup (VRAM hits + GPU promote)
        //    and scr_dedup (HostExpertTier RAM -> GPU transient scratch) on partial-VRAM EXL3.
        {
            const std::vector<uint32_t> p_v(p1.begin(), p1.begin() + 32);
            const std::vector<uint32_t> v_blk(p1.begin() + 32, p1.begin() + 37);
            const int vn = int(v_blk.size());
            std::vector<uint32_t> ref_vnext(size_t(vn), 0u);
            std::vector<float> ref_vlg(size_t(vn) * size_t(V), 0.f);
            {
                auto ref_v = make_ds41_engine(g, cfg, ctx, {0, uint32_t(cfg.n_layer)}, {}, 0,
                                              /*reference_quant=*/true, 0);
                ref_v->set_ignore_eos(true);
                check(ref_v->prefill_state(p_v, 0), "EXL3 verify dedup: full-bank prefill_state");
                ref_v->verify(v_blk.data(), vn, 32u, ref_vnext.data());
                ds41_check(cudaMemcpy(ref_vlg.data(), ref_v->verify_logits(), ref_vlg.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost), "copying full-bank verify logits");
                ref_v->commit(0);
            }

            // 5a) Force all HostTier RAM misses onto GPU transient scratch (scr_dedup) with 0 CPU AVX2 fallback
            //     by setting huge CPU cost and warming v_blk into VRAM+HostTier first -> must be bit-identical!
            eng->spec_abort(0);
            HostTierCpuExec::StageProf cpu_prof{};
            if (ds.cpu_exec) ds.cpu_exec->set_stage_prof(&cpu_prof);
            ds.layer_cpu_cost.assign(size_t(cfg.n_layer), HostTierCpuTiming{100.0, 10.0, 4});
            check(eng->prefill_state(p_v, 0), "EXL3 verify dedup (5a): partial-VRAM prefill_state");
            std::vector<uint32_t> warm_next(size_t(vn), 0u), got_vnext(size_t(vn), 0u);
            eng->verify(v_blk.data(), vn, 32u, warm_next.data());  // warms cold disk experts of v_blk into HostTier RAM
            eng->commit(0);
            cpu_prof = {};
            const uint64_t tier_hits_before = ds.host_tier->index_stats().hits;
            const uint64_t up_bytes_before = ds.bank->stats().transfer_bytes;
            eng->verify(v_blk.data(), vn, 32u, got_vnext.data());
            std::vector<float> got_vlg(size_t(vn) * size_t(V), 0.f);
            ds41_check(cudaMemcpy(got_vlg.data(), eng->verify_logits(), got_vlg.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost), "copying partial-VRAM verify logits");
            eng->commit(0);
            check(ds.host_tier->index_stats().hits > tier_hits_before &&
                      ds.bank->stats().transfer_bytes > up_bytes_before &&
                      cpu_prof.s1_up_ms == 0.0,
                  "EXL3 verify dedup (5a): hit HostExpertTier RAM and executed GPU scr_dedup with 0 CPU calls");
            check(got_vnext == ref_vnext &&
                      std::memcmp(got_vlg.data(), ref_vlg.data(), got_vlg.size() * sizeof(float)) == 0,
                  "EXL3 verify dedup (5a): run_moe_cpu_lane can_dedup + scr_dedup n=5 matches full-bank bitwise");

            // 5b) Restore fast CPU cost -> hybrid VRAM can_dedup + GPU scr_dedup + CPU AVX2 verify parity.
            cpu_prof = {};
            ds.layer_cpu_cost.assign(size_t(cfg.n_layer), HostTierCpuTiming{0.0001, 0.00001, 4});
            std::vector<uint32_t> got_mix_next(size_t(vn), 0u);
            eng->verify(v_blk.data(), vn, 32u, got_mix_next.data());
            std::vector<float> got_mix_lg(size_t(v_blk.size()) * size_t(V), 0.f);
            ds41_check(cudaMemcpy(got_mix_lg.data(), eng->verify_logits(), got_mix_lg.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost), "copying hybrid verify logits");
            eng->commit(0);
            if (ds.cpu_exec) ds.cpu_exec->set_stage_prof(nullptr);
            float mix_diff = 0.f;
            for (size_t i = 0; i < got_mix_lg.size(); ++i)
                mix_diff = std::max(mix_diff, std::fabs(got_mix_lg[i] - ref_vlg[i]));
            check(cpu_prof.s1_up_ms > 0.0 && got_mix_next == ref_vnext && mix_diff < 0.05f,
                  "EXL3 verify dedup (5b): hybrid CPU-lane (cpu ran) + can_dedup + scr_dedup n=5 parity (max_abs=" +
                      std::to_string(mix_diff) + ")");
        }

        ds.pf_nvme_ring.reset();
        ds.bank->set_host_tier(nullptr);
    }
    std::filesystem::remove_all(pdir);
    std::puts("ds41 test: EXL3 3-stage prefill pipeline (cold/warm/borrowed/cancel) OK");
}

struct TestTpChannel final : ByteChannel {
    explicit TestTpChannel(std::shared_ptr<TpComm> t) : tp(std::move(t)) {}
    void send(const void * p, size_t n) override { tp->ctl_send(p, n); }
    void recv(void * p, size_t n) override { tp->ctl_recv(p, n); }
    bool alive() const noexcept override { return tp->alive(); }
    void shutdown() noexcept override { tp->shutdown(); }
    std::shared_ptr<TpComm> tp;
};

void test_inproc_split_parity(const std::string & iq_path) {
    const GgufFile g = gguf_open(iq_path);
    const Ds41Config cfg = ds41_parse_config(g);
    const uint32_t ctx = 1600, V = uint32_t(cfg.vocab);  // longer than the SWA ring, so a long reply wraps it
    const uint32_t mid = uint32_t(cfg.n_layer / 2);

    std::vector<uint32_t> p_txt(48);
    for (size_t i = 0; i < p_txt.size(); ++i) p_txt[i] = uint32_t((i * 7 + 5) % V);

    auto ref = make_ds41_engine(g, cfg, ctx, {0, uint32_t(cfg.n_layer)}, {}, 0, /*reference_quant=*/true, 0, nullptr, true);
    ref->set_ignore_eos(true);
    ref->spec_begin(p_txt, 8, -1);
    std::vector<float> ref_lg;
    check(ref->first_logits(ref_lg), "inproc ref first_logits ready");
    while (ref->spec_advance()) {}
    const auto ref_tok = ref->spec_finish(nullptr);

    std::vector<uint32_t> p_t2 = p_txt;
    p_t2.insert(p_t2.end(), ref_tok.begin(), ref_tok.end());
    for (int j = 0; j < 6; ++j) p_t2.push_back(uint32_t((j * 11 + 3) % V));
    const auto ref_t2 = ref->generate_spec(p_t2, 6, -1, nullptr);

    // Exercise 2-rank in-process split end-to-end (even on a 1-GPU machine via {0, 0}).
    {
        const std::vector<int> devs = {0, 0};
        auto comms = TpComm::make_inproc(devs);
        const std::array<LayerRange, 2> ranges{{{0, mid}, {mid, uint32_t(cfg.n_layer)}}};

        std::unique_ptr<LockstepEngine> r1;
        std::atomic<bool> r1_joined{false};
        std::exception_ptr r1_err;
        std::mutex init_mu;
        std::condition_variable init_cv;
        bool r1_ready = false;

        std::thread th1([&] {
            try {
                auto inner = make_ds41_engine(g, cfg, ctx, ranges[1], comms[1], 0, /*reference_quant=*/true, 0, nullptr, true);
                r1 = std::make_unique<LockstepEngine>(std::move(inner), std::make_shared<TestTpChannel>(comms[1]), 1);
                {
                    std::lock_guard<std::mutex> lk(init_mu);
                    r1_ready = true;
                }
                init_cv.notify_all();
                r1->follow();
            } catch (...) {
                r1_err = std::current_exception();
                comms[1]->shutdown();
                {
                    std::lock_guard<std::mutex> lk(init_mu);
                    r1_ready = true;
                }
                init_cv.notify_all();
            }
            r1.reset();
            r1_joined.store(true, std::memory_order_release);
        });

        auto inner0 = make_ds41_engine(g, cfg, ctx, ranges[0], comms[0], 0, /*reference_quant=*/true, 0, nullptr, true);
        auto r0 = std::make_unique<LockstepEngine>(std::move(inner0), std::make_shared<TestTpChannel>(comms[0]), 0);
        r0->attach_cleanup([&th1] { if (th1.joinable()) th1.join(); });
        {
            std::unique_lock<std::mutex> lk(init_mu);
            init_cv.wait(lk, [&] { return r1_ready; });
        }
        if (r1_err) {
            comms[0]->shutdown();
            r0.reset();
            std::rethrow_exception(r1_err);
        }

        r0->set_ignore_eos(true);
        r0->spec_begin(p_txt, 8, -1);
        std::vector<float> got_lg;
        check(r0->first_logits(got_lg), "inproc split first_logits ready");
        while (r0->spec_advance()) {}
        const auto got_tok = r0->spec_finish(nullptr);
        check(got_tok == ref_tok, "2-rank in-process split Turn-1 matches single-GPU token-for-token");

        float max_diff = 0.f;
        for (size_t i = 0; i < ref_lg.size() && i < got_lg.size(); ++i)
            max_diff = std::max(max_diff, std::fabs(ref_lg[i] - got_lg[i]));
        check(got_lg.size() == ref_lg.size() && max_diff < 1e-4f,
              "2-rank in-process split logits match single-GPU within 1e-4f");

        check(r0->prefix_reuse(0, p_t2) >= uint32_t(p_txt.size()), "2-rank in-process split prefix_reuse hits");
        const auto got_t2 = r0->generate_spec(p_t2, 6, -1, nullptr);
        check(got_t2 == ref_t2, "2-rank in-process split Turn-2 prefix reuse matches single-GPU token-for-token");

        // #294: both ranks restore their save point after a long reply whose tokens the next turn drops.
        r0->generate_spec(p_t2, 1200, -1, nullptr);
        std::vector<uint32_t> p_t3 = p_t2;
        for (int j = 0; j < 10; ++j) p_t3.push_back(uint32_t((j * 13 + 1) % V));
        check(r0->prefix_reuse(0, p_t3) == uint32_t(p_t2.size()) / 2 * 2, "2-rank split keeps the prompt after a long reply");
        ref->spec_abort(0);
        check(r0->generate_spec(p_t3, 6, -1, nullptr) == ref->generate_spec(p_t3, 6, -1, nullptr),
              "2-rank split after a dropped long reply matches a cold single GPU");

        // Recoverable rank-0 set_prompt_images error keeps the 2-rank split alive and clears rank-1 pending images.
        bool threw_split_img = false;
        try {
            r0->set_prompt_images({{10u, 8, 1, nullptr, 555ull}});
        } catch (const std::invalid_argument &) {
            threw_split_img = true;
        }
        check(threw_split_img && r0->available(),
              "2-rank in-process split stays available after rank-0 set_prompt_images validation failure");
        r0->spec_abort(0);
        const auto got_after_img_err = r0->generate_spec(p_txt, 8, -1, nullptr);
        check(got_after_img_err == ref_tok,
              "2-rank in-process split matches single-GPU after recoverable set_prompt_images failure");

        r0->stop_followers();
        check(r1_joined.load(std::memory_order_acquire), "stop_followers joined in-process follower thread");
        r0.reset();
    }

    // Exercise TQLLM_DS41_DRAFT=1 session n-gram drafting in 2-rank in-process split across three turns.
    {
        struct EnvGuard {
            const char * key;
            bool had = false;
            std::string prev;
            EnvGuard(const char * k, const char * val) : key(k) {
                const char * cur = std::getenv(k);
                had = cur != nullptr;
                if (had) prev = cur;
                set(val);
            }
            ~EnvGuard() { set(had ? prev.c_str() : nullptr); }
            void set(const char * val) const {
#ifdef _WIN32
                _putenv_s(key, val ? val : "");
#else
                if (val) setenv(key, val, 1);
                else unsetenv(key);
#endif
            }
        };
        const EnvGuard draft_guard("TQLLM_DS41_DRAFT", "1");
        const EnvGuard suffix_guard("TQLLM_DS41_SUFFIX_DRAFT", nullptr);
        const std::vector<int> devs = {0, 0};
        auto comms = TpComm::make_inproc(devs);
        const std::array<LayerRange, 2> ranges{{{0, mid}, {mid, uint32_t(cfg.n_layer)}}};
        std::unique_ptr<LockstepEngine> r1;
        std::thread th1([&] {
            auto inner = make_ds41_engine(g, cfg, ctx, ranges[1], comms[1], 0, /*reference_quant=*/true, 0, nullptr, true);
            r1 = std::make_unique<LockstepEngine>(std::move(inner), std::make_shared<TestTpChannel>(comms[1]), 1);
            r1->follow();
            r1.reset();
        });
        auto inner0 = make_ds41_engine(g, cfg, ctx, ranges[0], comms[0], 0, /*reference_quant=*/true, 0, nullptr, true);
        auto r0 = std::make_unique<LockstepEngine>(std::move(inner0), std::make_shared<TestTpChannel>(comms[0]), 0);
        r0->attach_cleanup([&th1] { if (th1.joinable()) th1.join(); });
        r0->set_ignore_eos(true);
        const auto n1 = r0->generate_spec(p_txt, 8, 0, nullptr);
        const auto n2 = r0->generate_spec(p_t2, 6, 0, nullptr);
        // Repeating p_txt reuses Turn 1's recorded n-gram history, providing a known continuation
        // so multi-token draft broadcast + verify runs across both ranks.
        std::array<uint64_t, 5> replay{};
        const auto n3 = r0->generate_spec(p_txt, 8, 0, replay.data());
        check(n1 == ref_tok && n2 == ref_t2 && n3 == ref_tok,
              "TQLLM_DS41_DRAFT=1 2-rank in-process split matches greedy single-GPU");
        check(replay[1] > 0 && replay[2] > 0,
              "TQLLM_DS41_DRAFT=1 2-rank in-process split replay drafted and accepted n-gram tokens");
        r0->stop_followers();
        r0.reset();
    }

    // When >= 2 SM80+ GPUs exist, also exercise automatic Model(..., --split layer) in-process launch.
    int count = 0;
    if (cudaGetDeviceCount(&count) == cudaSuccess && count >= 2 && device_caps(1).mma_m16n8) {
        EngineOptions opt;
        opt.split_layers = true;
        opt.fit = false;
        opt.prompt_cache = true;
        opt.prompt_cache_set = true;
        opt.split_at = {mid};
        Model m(iq_path, "", ctx, 1, opt);
        const auto m_tok = m.generate_spec(p_txt, 8, -1, nullptr);
        check(m_tok == ref_tok, "auto Model --split layer in-process launch matches single-GPU token-for-token");
    }

    std::puts("ds41 test: in-process split parity OK");
}

}  // namespace

int ds41_check_verify_parity(const GgufFile &gx, const Ds41Config &cfg_x, uint32_t ctx,
                             const std::vector<uint32_t> &prompt, int mt, const char *label) {
    int fails = 0;
    const LayerRange range{0, uint32_t(cfg_x.n_layer)};
    const int V = cfg_x.vocab;
    auto es = make_ds41_engine(gx, cfg_x, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
    auto ev = make_ds41_engine(gx, cfg_x, ctx, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
    if (mt == 1) {
        tqllm_cuda::set_expert_mt(8, 1);
        tqllm_cuda::set_expert_mt(11, 1);
    }
    es->set_ignore_eos(true);
    ev->set_ignore_eos(true);
    auto &dss = static_cast<Ds41Cuda &>(*es);
    auto &dsv = static_cast<Ds41Cuda &>(*ev);
    dss.spec_begin(prompt, 1, 0);
    dsv.spec_begin(prompt, 1, 0);
    uint32_t cur = dss.spec_tokens(0).at(0);
    const uint32_t pos = uint32_t(prompt.size());
    std::vector<uint32_t> seq(4), batch(4), vnext(4);
    std::vector<float> ls0(static_cast<size_t>(V));
    for (int k = 0; k < 4; ++k) {
        batch[size_t(k)] = cur;
        cur = dss.step(cur, pos + uint32_t(k), true, nullptr);
        seq[size_t(k)] = cur;
        if (k == 0 && cudaMemcpy(ls0.data(), es->logits(), size_t(V) * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            ++fails;
    }
    dsv.forward_verify(batch.data(), int(pos), 4, vnext.data(), /*client=*/false);
    std::vector<float> ls(static_cast<size_t>(V)), lv0(static_cast<size_t>(V)), lv3(static_cast<size_t>(V));
    if (cudaMemcpy(ls.data(), es->logits(), size_t(V) * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(lv0.data(), ev->logits(), size_t(V) * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(lv3.data(), ev->logits() + size_t(3) * size_t(V), size_t(V) * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        ++fails;
    dsv.commit_verify(4);
    if (mt == 1) {
        tqllm_cuda::set_expert_mt(8, 2);
        tqllm_cuda::set_expert_mt(11, 2);
    }
    float md0 = 0.f, md3 = 0.f;
    for (size_t i = 0; i < size_t(V); ++i) {
        md0 = std::max(md0, std::fabs(ls0[i] - lv0[i]));
        md3 = std::max(md3, std::fabs(ls[i] - lv3[i]));
    }
    if (seq != vnext || md0 >= 1e-4f || md3 >= 1e-4f) {
        std::fprintf(stderr, "FAIL: %s mt=%d md0=%.6g md3=%.6g seq==vnext:%d\n", label, mt, md0, md3, seq == vnext ? 1 : 0);
        ++fails;
    }
    return fails;
}

void test_gb10_short_prefill_2gram_suffix_and_large_slack(const std::string &iq_path) {
    const auto g = gguf_open(iq_path);
    const auto cfg = ds41_parse_config(g);
    const LayerRange range{0, uint32_t(cfg.n_layer)};
    const int V = cfg.vocab;

    // 1) High-residency unanimous 2-gram SuffixCopy: build a prompt where every [A, B] is followed by [C, D, E]
    //    (with varied tokens before A so max match at the end [..., X, A, B] is strictly 2 tokens, where old
    //    min_match=4 SuffixCopy proposed 0 drafts). Verify st_on[1] >= 2 and greedy output matches drafts=-1.
    {
        const uint32_t A = 1 % V, B = 2 % V, C = 3 % V, D = 4 % V, E = 5 % V;
        std::vector<uint32_t> p2;
        for (int k = 0; k < 4; ++k) {
            p2.push_back(uint32_t((10 + k * 3) % V));
            p2.push_back(A);
            p2.push_back(B);
            p2.push_back(C);
            p2.push_back(D);
            p2.push_back(E);
        }
        p2.push_back(uint32_t(29 % V));
        p2.push_back(A);
        p2.push_back(B);

        auto off = make_ds41_engine(g, cfg, 512, range, {}, 0, /*reference_quant=*/true, 0, nullptr, true);
        auto on = make_ds41_engine(g, cfg, 512, range, {}, 0, /*reference_quant=*/true, 0, nullptr, true);
        off->set_ignore_eos(true);
        on->set_ignore_eos(true);
        uint64_t st_off[5] = {}, st_on[5] = {};
        const auto t_off = off->generate_spec(p2, 8, -1, st_off);
        const auto t_on = on->generate_spec(p2, 8, 4, st_on);
        check(st_off[1] == 0 && st_on[1] >= 2, "high-residency SuffixCopy proposes drafts on unanimous 2-token suffix");
        check(t_on == t_off, "high-residency 2-gram SuffixCopy matches baseline token-for-token");

        // Incremental short-chunk continuation (n=20 <= 64, pos > 0, async Engram + split hit/miss + scan protect):
        std::vector<uint32_t> turn2 = p2;
        for (int i = 0; i < 20; ++i) turn2.push_back(uint32_t((i * 7 + 11) % V));
        const auto c2_reused = on->generate_spec(turn2, 6, -1, nullptr);
        auto cold = make_ds41_engine(g, cfg, 512, range, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
        cold->set_ignore_eos(true);
        const auto c2_cold = cold->generate_spec(turn2, 6, -1, nullptr);
        check(c2_reused == c2_cold, "short incremental prefill (async Engram + pinned route) matches cold engine");
    }

    // 2) >=16K context SWA rewind slack (>1024 stripped <think> tokens):
    //    Advance 1200 tokens past a 64-token prefix on a ctx=16384 prompt_reuse=true engine, then rewind to 64.
    //    Old ring_rows (512 + 1024 = 1536) lost SWA rows < 1264 - 1536? At prefix=600, +1200 -> pos=1800:
    //    old swa_retained_from = 1800 - 1536 = 264 > oldest_need (600 - 512 + 1 = 89) -> returned 0!
    //    New ring_rows (512 + 4096 = 4608 at ctx=16384) retains from 0 -> returns full 600-token prefix!
    {
        auto eng16k = make_ds41_engine(g, cfg, 16384, range, {}, 0, /*reference_quant=*/true, 0, nullptr, true);
        std::vector<uint32_t> full_hist(1800);
        for (size_t i = 0; i < full_hist.size(); ++i) full_hist[i] = uint32_t((i * 5 + 1) % V);
        eng16k->prefill_state(full_hist, 0);
        std::vector<uint32_t> stripped_turn2(full_hist.begin(), full_hist.begin() + 600);
        for (int i = 0; i < 16; ++i) stripped_turn2.push_back(uint32_t((i * 3 + 2) % V));
        const uint32_t reused = eng16k->prefix_reuse(0, stripped_turn2);
        check(reused == 600, ">=16K SWA slack preserves prefix KV cache across 1200-token stripped <think> rewind");
    }
}

// #294: a reply longer than the SWA ring slack, whose tokens the next turn drops (stripped <think>), must not reset the
// prefix cache: the next turn resumes at the end of the last prompt, or at the nearest earlier prompt end.
void test_cuda_long_reply_rewind(const std::string &iq_path) {
    const auto g = gguf_open(iq_path);
    const auto cfg = ds41_parse_config(g);
    const LayerRange range{0, uint32_t(cfg.n_layer)};
    for (int window : {0, 128}) {  // chunked and layer-major prefill
        const std::string mode = window ? "layer-major " : "chunked ";
        auto engine = make_ds41_engine(g, cfg, 4096, range, {}, 0, true);
        auto cold = make_ds41_engine(g, cfg, 4096, range, {}, 0, true);
        auto kept = make_ds41_engine(g, cfg, 4096, range, {}, 0, true);  // same turns, short replies: its ring never wraps
        for (auto *e : {engine.get(), cold.get(), kept.get()}) {
            e->set_ignore_eos(true);
            ds41_set_prefill_window(*e, window);
        }
        std::vector<uint32_t> ids(200);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t((i * 11 + i / 7 + 1) % cfg.vocab);
        auto long_reply = [&] { while (engine->spec_advance()) {} };
        auto turn = [&](uint32_t want, uint32_t limit, const std::string &label) {
            const uint32_t reuse = engine->prefix_reuse(0, ids);
            check(reuse == want, mode + label + " reuses " + std::to_string(reuse) + ", want " + std::to_string(want));
            engine->spec_begin(ids, limit, -1);
            cold->spec_abort(0);
            cold->spec_begin(ids, 4, -1);
            // The control resumes at the same position over rows that never left the ring: restored rows must be exact.
            kept->spec_abort(0);
            if (want) kept->spec_begin({ids.begin(), ids.begin() + want}, 2, -1);
            kept->spec_begin(ids, 4, -1);
            std::vector<float> got_logits, kept_logits;
            check(engine->first_logits(got_logits) && kept->first_logits(kept_logits) && got_logits == kept_logits,
                  mode + label + " logits equal a ring that never wrapped");
            while (cold->spec_advance()) {}
            const auto want_tok = cold->spec_tokens(0);
            long_reply();
            const auto got = engine->spec_tokens(0);
            check(got.size() == limit && std::equal(want_tok.begin(), want_tok.end(), got.begin()), mode + label + " tokens vs cold");
        };
        auto say = [&](size_t n, uint32_t seed) { for (size_t i = 0; i < n; ++i) ids.push_back(uint32_t((i * 7 + seed) % cfg.vocab)); };
        turn(0, 1200, "first turn");
        say(700, 2);
        turn(200, 1200, "turn after a dropped long reply");
        ids.resize(600);
        ids.back() = (ids.back() + 1) % uint32_t(cfg.vocab);
        say(80, 5);
        turn(200, 1200, "edit in the middle falls back to the earlier prompt end");
        say(30, 9);
        turn(680, 4, "third dropped long reply");
    }
    std::fprintf(stderr, "ds41 test: rewind past a long reply OK\n");
}

void test_super_prefill_parity(const std::string &iq_path) {
    const GgufFile g = gguf_open(iq_path);
    const Ds41Config cfg = ds41_parse_config(g);
    const uint32_t ctx = 12352, total = 12288, V = uint32_t(cfg.vocab);
    const LayerRange full{0, uint32_t(cfg.n_layer)};
    std::vector<uint32_t> prompt(total);
    for (uint32_t i = 0; i < total; ++i) prompt[i] = (i * 11u + (i / 13u) * 7u + 3u) % V;

    // Baseline: pf_window=2048 (< kDs41PlanPrefillBaseMax) stays on prefill_layer_major_window.
    std::vector<float> ref_lg;
    std::vector<uint32_t> ref_tok;
    {
        auto ref = make_ds41_engine(g, cfg, ctx, full, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
        ref->set_ignore_eos(true);
        ds41_set_prefill_window(*ref, 2048);
        ref->chunked_prefill()->spec_prefill_begin(prompt, 4, -1);
        check(static_cast<const Ds41Cuda &>(*ref).super_pf_work == nullptr, "super prefill baseline stayed non-super");
        while (ref->chunked_prefill()->spec_prefill_step()) {}
        check(ref->first_logits(ref_lg), "super prefill ref first_logits ready");
        while (ref->spec_advance()) {}
        ref_tok = ref->spec_finish(nullptr);
    }

    auto max_abs = [V](const std::vector<float> &a, const std::vector<float> &b) {
        if (a.size() != size_t(V) || b.size() != size_t(V)) return std::numeric_limits<float>::infinity();
        float md = 0.f;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<float>::infinity();
            md = std::max(md, std::fabs(a[i] - b[i]));
        }
        return md;
    };
    // #343: each GPU path is checked against the CPU FP32 reference; the int8-activation MMQ paths sit 0.037..0.061 from it
    // (3090 sm_86 and 5060 Ti sm_120), so window and super prefill can differ by up to the sum of their errors
    // (measured 0.036 on sm_86, 0.073 on sm_120). Limits: 0.08 per path vs CPU, 0.15 between the two GPU paths.
    constexpr float kVsCpu = 0.08f, kVsWindow = 0.15f;
    std::vector<float> cpu_lg;
    {
        Ds41CpuRef cpu(g, cfg, Ds41ActQuant::Reference);
        const auto all = cpu.forward_sequence(std::vector<int32_t>(prompt.begin(), prompt.end()));
        cpu_lg.assign(all.end() - V, all.end());
    }
    {
        const float mc = max_abs(cpu_lg, ref_lg);
        check(mc < kVsCpu, "super prefill window baseline vs CPU reference (max_abs=" + std::to_string(mc) + ")");
    }

    // 1-GPU super-prefill (pf_window=4096 -> super_cap=12288, M=3 sub-windows).
    {
        auto sup = make_ds41_engine(g, cfg, ctx, full, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
        sup->set_ignore_eos(true);
        ds41_set_prefill_window(*sup, 4096);
        const bool can_super = ds41_prefill_window(*sup) >= 4096;
        sup->chunked_prefill()->spec_prefill_begin(prompt, 4, -1);
        const auto &ds = static_cast<const Ds41Cuda &>(*sup);
        if (can_super) {
            check(ds.super_pf_work && ds.super_pf_work->super_cap > 4096,
                  "1-GPU super prefill allocated super_pf_work (> 4096)");
        }
        while (sup->chunked_prefill()->spec_prefill_step()) {}
        check(ds.super_pf_work == nullptr, "1-GPU super prefill released super_pf_work after prefill");
        std::vector<float> sup_lg;
        check(sup->first_logits(sup_lg), "1-GPU super prefill first_logits ready");
        while (sup->spec_advance()) {}
        const auto sup_tok = sup->spec_finish(nullptr);
        const float md = max_abs(ref_lg, sup_lg), mc = max_abs(cpu_lg, sup_lg);
        check(md < kVsWindow && sup_tok == ref_tok,
              "1-GPU super prefill parity vs window baseline (max_abs=" + std::to_string(md) + ")");
        check(mc < kVsCpu, "1-GPU super prefill vs CPU reference (max_abs=" + std::to_string(mc) + ")");
    }

    // 2-rank in-process split at cut=4 (exercises outgoing/incoming topk + candidates relay, Engram, and super_cap agreement).
    {
        const uint32_t cut = 4;
        auto comms = TpComm::make_inproc({0, 0});
        const std::array<LayerRange, 2> ranges{{{0, cut}, {cut, uint32_t(cfg.n_layer)}}};
        std::exception_ptr r1_err;
        std::mutex init_mu;
        std::condition_variable init_cv;
        bool r1_ready = false;

        std::thread th1([&] {
            std::unique_ptr<LockstepEngine> r1;
            try {
                auto inner = make_ds41_engine(g, cfg, ctx, ranges[1], comms[1], 0, /*reference_quant=*/true, 0, nullptr, false);
                const int32_t w_mine = int32_t(ds41_prefill_window(*inner));
                std::array<int32_t, 2> w_all{};
                comms[1]->ctl_all_gather(&w_mine, w_all.data(), sizeof w_mine);
                ds41_set_prefill_window(*inner, std::min({int(w_all[0]), int(w_all[1]), 4096}));
                r1 = std::make_unique<LockstepEngine>(std::move(inner), std::make_shared<TestTpChannel>(comms[1]), 1);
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

        auto inner0 = make_ds41_engine(g, cfg, ctx, ranges[0], comms[0], 0, /*reference_quant=*/true, 0, nullptr, false);
        const int32_t w_mine = int32_t(ds41_prefill_window(*inner0));
        std::array<int32_t, 2> w_all{};
        comms[0]->ctl_all_gather(&w_mine, w_all.data(), sizeof w_mine);
        const int agreed_win = std::min({int(w_all[0]), int(w_all[1]), 4096});
        ds41_set_prefill_window(*inner0, agreed_win);
        const bool can_super = ds41_prefill_window(*inner0) >= 4096;
        auto *raw0 = static_cast<Ds41Cuda *>(inner0.get());
        auto r0 = std::make_unique<LockstepEngine>(std::move(inner0), std::make_shared<TestTpChannel>(comms[0]), 0);
        {
            std::unique_lock<std::mutex> lk(init_mu);
            init_cv.wait(lk, [&] { return r1_ready; });
        }
        if (r1_err) {
            r0.reset();
            std::rethrow_exception(r1_err);
        }
        r0->set_ignore_eos(true);
        bool r0_super = false;
        {
            PrefillCancellation probe([&] {
                if (raw0->super_pf_work && raw0->super_pf_work->super_cap > 4096) r0_super = true;
                return false;
            });
            r0->spec_begin(prompt, 4, -1);
        }
        if (can_super) check(r0_super, "2-rank super prefill agreed and allocated super_pf_work (> 4096)");
        check(raw0->super_pf_work == nullptr, "2-rank super prefill released super_pf_work after prefill");
        std::vector<float> sp_lg;
        check(r0->first_logits(sp_lg), "2-rank super prefill first_logits ready");
        while (r0->spec_advance()) {}
        const auto sp_tok = r0->spec_finish(nullptr);
        r0->stop_followers();
        guard.stopped = true;
        r0.reset();
        const float md = max_abs(ref_lg, sp_lg), mc = max_abs(cpu_lg, sp_lg);
        check(md < kVsWindow && sp_tok == ref_tok,
              "2-rank super prefill parity vs window baseline (max_abs=" + std::to_string(md) + ")");
        check(mc < kVsCpu, "2-rank super prefill vs CPU reference (max_abs=" + std::to_string(mc) + ")");
    }
    std::fprintf(stderr, "ds41 test: super prefill 1-GPU & 2-rank split parity OK\n");
}

void test_heavy_expert_pre_dq_parity(const std::string &parent_dir) {
    if (!device_caps(0).mma_m16n8) return;
    const std::string dir = write_synth_exl3_target_folder(parent_dir, /*graph_eligible=*/false,
                                                           /*experts_override=*/2, "synth-ds41-exl3-predq",
                                                           /*heavy_pre_dq=*/true);
    const GgufFile g = gguf_open(dir);
    const Ds41Config cfg = ds41_parse_config(g);
    ds41_validate_schema(g, cfg);
    // 8296 tokens with E=2, K=2 -> both experts receive 8296 > 4096 assignments (slices: 4096 + 4096 + 104 < 256).
    const uint32_t ctx = 8448, total = 8296, V = uint32_t(cfg.vocab);
    const LayerRange full{0, uint32_t(cfg.n_layer)};
    std::vector<uint32_t> prompt(total);
    for (uint32_t i = 0; i < total; ++i) prompt[i] = (i * 13u + (i / 17u) * 5u + 3u) % V;

    auto run_eng = [&](int win, bool shrink_dq, std::vector<float> &lg_out) {
        auto eng = make_ds41_engine(g, cfg, ctx, full, {}, 0, /*reference_quant=*/true, 0, nullptr, false);
        eng->set_ignore_eos(true);
        ds41_set_prefill_window(*eng, win);
        auto &ds = static_cast<Ds41Cuda &>(*eng);
        const size_t fh = size_t(cfg.ff_exp) * size_t(cfg.hidden);
        if (win >= 4096) {
            check(ds.dequant_half_elems >= 3u * fh,
                  "heavy pre-dq fixture allocates >= 3*F*H elements in dequant_half");
            if (shrink_dq) ds.dequant_half_elems = fh;
        }
        eng->chunked_prefill()->spec_prefill_begin(prompt, 4, -1);
        if (win >= 4096 && ds41_prefill_window(*eng) >= 4096) {
            check(ds.super_pf_work && ds.super_pf_work->super_cap == int(total),
                  "heavy pre-dq test entered 1-pass super-prefill (> 4096 tokens/expert)");
        }
        while (eng->chunked_prefill()->spec_prefill_step()) {}
        check(eng->first_logits(lg_out), "heavy pre-dq first_logits ready");
        while (eng->spec_advance()) {}
        return eng->spec_finish(nullptr);
    };

    std::vector<float> lg_win, lg_pre, lg_nopre;
    const auto tok_win = run_eng(2048, false, lg_win);    // 4x 2074-tok windows (all cuBLAS, use_pre_dq=false)
    const auto tok_pre = run_eng(4096, false, lg_pre);    // 1-pass super 8296 (4096+4096+104, use_pre_dq=true)
    const auto tok_nopre = run_eng(4096, true, lg_nopre); // 1-pass super 8296 (can_pre_dq_all=false, tail 104 native X3)
    auto max_abs = [V](const std::vector<float> &a, const std::vector<float> &b) {
        if (a.size() != size_t(V) || b.size() != size_t(V)) return std::numeric_limits<float>::infinity();
        float md = 0.f;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<float>::infinity();
            md = std::max(md, std::fabs(a[i] - b[i]));
        }
        return md;
    };
    const float d_win = max_abs(lg_win, lg_pre);
    const float d_nopre = max_abs(lg_nopre, lg_pre);
    std::fprintf(stderr, "ds41 heavy-expert pre-dq parity: vs_win=%.4g vs_nopre=%.4g\n", d_win, d_nopre);
    check(d_win < 0.05f && tok_pre == tok_win,
          "heavy-expert pre-dq (4096+4096+104) matches 2048-window cuBLAS baseline (max_abs=" +
              std::to_string(d_win) + ")");
    check(d_nopre < 0.05f && tok_pre == tok_nopre,
          "heavy-expert pre-dq matches non-pre-dq fallback on same super-prefill (max_abs=" +
              std::to_string(d_nopre) + ")");
    std::filesystem::remove_all(dir);
    std::puts("ds41 test: heavy-expert single pre-dequant parity OK");
}

int ds41_cuda_int8_tests(const std::string &iq_path);
int ds41_cuda_yoco_tests(const std::string &iq_path);

int ds41_cuda_serve_ext_tests(const std::string &iq_path) {
    g_failures = 0;
    test_exl3_target_end_to_end(std::filesystem::path(iq_path).parent_path().string());
    test_exl3_prefill_3stage_pipeline(std::filesystem::path(iq_path).parent_path().string());
    test_heavy_expert_pre_dq_parity(std::filesystem::path(iq_path).parent_path().string());
    g_failures += ds41_cuda_int8_tests(iq_path);
    g_failures += ds41_cuda_yoco_tests(iq_path);
    test_vision_images_and_reuse(iq_path);
    test_gguf_load_into_parity();
    test_gguf_cpu_lane_parity();
    test_mixed_gguf_routed_parity(iq_path);
    test_inproc_split_parity(iq_path);
    test_super_prefill_parity(iq_path);
    test_gb10_short_prefill_2gram_suffix_and_large_slack(iq_path);
    test_cuda_long_reply_rewind(iq_path);
    return g_failures;
}
