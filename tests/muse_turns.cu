// Muse Glimmer 1.5 with --prompt-cache on: a follow-up turn after a long answer reads only the new tokens (#383).
#include "device_caps.hpp"
#include "muse_engine.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace tqllm {

// Uses the target and drafter files of run_muse15_sampled_spec_case.
int run_muse15_turn_reuse_case(const std::filesystem::path & dir, int gpu_count) {
    const GgufFile target = gguf_open((dir / "muse15_tqt3_3090_quant.gguf").string());
    const std::string drafter = (dir / "muse15_bf16_dflash_hf").string();
    constexpr uint32_t kContext = 8192, kLong = 2600;  // the answer passes the window ring (rows + window + slack) once
    std::vector<uint32_t> first(300);
    for (size_t i = 0; i < first.size(); ++i) first[i] = uint32_t(1 + (i * 7 + i / 5) % 58);
    std::vector<uint32_t> second = first;
    for (uint32_t t : {9u, 21u, 33u, 5u, 47u, 2u, 18u}) second.push_back(t);

    int fails = 0;
    auto check = [&](bool ok, const char * mode, const char * what) {
        if (ok) return;
        std::printf("FAIL [muse15_turns:%s] %s\n", mode, what);
        ++fails;
    };
    auto run = [](Engine & e, const std::vector<uint32_t> & p, uint32_t n) {
        e.set_ignore_eos(true);
        e.spec_begin(p, n, 0);
        while (e.spec_advance()) {}
        return e.spec_finish(nullptr);
    };
    auto test = [&](const char * mode, const std::string & draft, bool layers, bool tp) {
        const std::vector<int> devs = layers || tp ? std::vector<int>{0, 1} : std::vector<int>{};
        auto make = [&](bool cache) {
            auto e = make_muse_engine_gguf(target, "", kContext, draft, "bf16", layers, layers ? std::vector<uint32_t>{2u} : std::vector<uint32_t>{}, devs, tp);
            e->set_prompt_cache(cache);
            return e;
        };
        auto e = make(true);
        // the state right after the first prompt, continued: the same bits the return after a long answer must give
        run(*e, first, 2);
        check(e->prefix_reuse(0, second) == first.size(), mode, "short answer: the prompt is kept");
        const auto want = run(*e, second, 64);
        e->spec_abort(0);
        run(*e, first, kLong);
        check(e->prefix_reuse(0, second) == first.size(), mode, "long answer: the prompt is kept");
        check(run(*e, second, 64) == want, mode, "long answer: the reply equals the one after a short answer");
        // and again from the turn that was itself resumed
        std::vector<uint32_t> third = second;
        third.insert(third.end(), {11u, 13u, 17u});
        check(e->prefix_reuse(0, third) == second.size(), mode, "third turn");
        // a thinking budget: the answer is cut and continued by a second prompt that holds it; the turn still ends at the first prompt
        for (uint32_t before : {500u, kLong}) {
            e->spec_abort(0);
            e->set_continuation(1);
            const auto cut = run(*e, first, before);
            std::vector<uint32_t> rest = first;
            rest.insert(rest.end(), cut.begin(), cut.end() - 4);
            rest.insert(rest.end(), {7u, 3u, 29u, 41u});
            e->set_continuation(2);
            check(e->prefix_reuse(0, rest) == rest.size() - 4u, mode, "cut answer: the second part keeps the first");
            run(*e, rest, kLong - before + 200u);
            e->set_continuation(0);
            check(e->prefix_reuse(0, second) == first.size(), mode, "cut answer: the prompt is kept");
            check(run(*e, second, 64) == want, mode, "cut answer: the reply equals the one after a short answer");
        }
        // a chat shortened twice: rows overwritten before the first cut are gone after it too, so the second cut reads afresh.
        // The lengths follow from the smallest ring: the first prompt laps it, the first cut fits it, the second ends in the lapped rows.
        const auto & m = static_cast<const muse_detail::MuseEngine &>(*e);
        const auto d = m.drafter_ring(m.sl(0)), t = m.model_ring(m.sl(0));
        const uint32_t ring = uint32_t(d.ring > 0 && d.ring < t.ring ? d.ring : t.ring), window = uint32_t(d.ring > 0 && d.ring < t.ring ? d.window : t.window);
        std::vector<uint32_t> text(2u * ring - window - 48u);
        for (size_t i = 0; i < text.size(); ++i) text[i] = uint32_t(1 + (i * 11 + i / 7) % 58);
        const std::vector<uint32_t> cut1(text.begin(), text.begin() + ring - 24), cut2(text.begin(), text.begin() + ring - window - 40);
        e->spec_abort(0);
        const auto fresh = run(*e, cut2, 64);
        e->spec_abort(0);
        run(*e, text, 1);
        check(e->prefix_reuse(0, cut1) == cut1.size() - 1u, mode, "first cut: the prompt is kept");
        run(*e, cut1, 1);
        check(e->prefix_reuse(0, cut2) == 0u, mode, "second cut: overwritten rows are not reused");
        check(run(*e, cut2, 64) == fresh, mode, "chat shortened twice: the reply equals a fresh one");
        auto off = make(false);
        run(*off, first, kLong);
        check(off->prefix_reuse(0, second) == 0u, mode, "cache off: nothing is kept");
    };
    test("plain", "", false, false);
    test("drafter", drafter, false, false);
    if (gpu_count >= 2) {
        test("layers", drafter, true, false);
        test("tp", drafter, false, true);
    }
    // Two chats in turn, each in its slot: a long answer in one leaves the kept prompt of the other as it is
    {
        auto make = [&](int slots) {
            auto e = make_muse_engine_gguf(target, "", kContext, drafter, "bf16", false, {}, {}, false, slots);
            e->set_prompt_cache(true);
            return e;
        };
        std::vector<uint32_t> other(first.rbegin(), first.rend()), other_next = other;
        other_next.insert(other_next.end(), {3u, 5u, 7u});
        auto alone = [&](const std::vector<uint32_t> & p, const std::vector<uint32_t> & next) {
            auto e = make(1);
            run(*e, p, kLong);
            return run(*e, next, 64);
        };
        const auto want = alone(first, second), want_other = alone(other, other_next);
        auto e = make(2);
        run(*e, first, kLong);
        e->select_slot(1);
        run(*e, other, kLong);
        check(e->prefix_reuse(0, second) == first.size() && e->prefix_reuse(1, other_next) == other.size(), "two chats", "both prompts are kept");
        e->select_slot(0);
        check(run(*e, second, 64) == want, "two chats", "the first chat goes on as it does alone");
        e->select_slot(1);
        check(run(*e, other_next, 64) == want_other, "two chats", "the second chat goes on as it does alone");
    }
    // Three slots on a card with room for one slot's K/V: a finished slot's kept K/V makes room for the next request, a running
    // slot's does not (16 GB, three users: "out of memory growing VMM KV cache to 128 tokens" with nothing running)
    if (muse_detail::MuseVmmBuffer::vmm_supported(0)) {
        using muse_detail::MuseVmmBuffer;
        static size_t limit = SIZE_MAX;
        const auto map_memory = MuseVmmBuffer::map_memory;
        MuseVmmBuffer::map_memory = [](CUmemGenericAllocationHandle * h, size_t bytes, const CUmemAllocationProp * prop) {
            return tqllm_cuda::dev_bytes_counter() + bytes > limit ? CUDA_ERROR_OUT_OF_MEMORY : cuMemCreate(h, bytes, prop, 0);
        };
        auto e = make_muse_engine_gguf(target, "", 131072u, drafter, "bf16", false, {}, {}, false, /*slots=*/3);
        const auto a = run(*e, first, 40), b = [&] { e->select_slot(1); return run(*e, second, 40); }();
        size_t one = tqllm_cuda::dev_bytes_counter();
        e->spec_abort(0);
        one -= tqllm_cuda::dev_bytes_counter();
        e->spec_abort(1);
        limit = tqllm_cuda::dev_bytes_counter() + one;
        e->select_slot(0);
        check(one > 0 && run(*e, first, 40) == a, "room for one", "first slot");
        e->select_slot(1);
        std::string error;
        try {
            e->set_ignore_eos(true);
            e->spec_begin(second, 40, 0);
        } catch (const std::exception & x) { error = x.what(); }
        check(error.empty() && e->prefix_reuse(0, second) == 0u, "room for one", "a finished slot makes room for the next request");
        if (error.empty()) {
            e->select_slot(2);
            try { e->spec_begin(first, 40, 0); } catch (const std::exception & x) { error = x.what(); }
            check(error.find("out of memory") != std::string::npos, "room for one", "a running slot keeps its K/V: the next one waits");
            e->spec_abort(2);
            e->select_slot(1);
            while (e->spec_advance()) {}
            check(e->spec_finish(nullptr) == b, "room for one", "the running answer is the same");
        }
        MuseVmmBuffer::map_memory = map_memory;
    }
    return fails;
}

// Synthetic Ora exllamav3/ Muse-Glimmer folder (K=4 rotated embed_tokens.trellis + .signs, 2 groups trimmed 512 -> 384,
// V=300 > 256 multi-chunk parallel decode, padded EXL3 lm_head 384 -> 300, mixed K=1.5..3.0 EXL3 layers).
int run_muse15_exl3_ora_case(const std::filesystem::path & dir) {
    namespace fs = std::filesystem;
    const fs::path exl = dir / "muse15_ora_exl3_hf";
    std::error_code ec;
    fs::remove_all(exl, ec);
    fs::create_directories(exl);

    struct StEnt {
        std::string dtype;
        std::vector<uint64_t> shape;
        std::vector<char> bytes;
    };
    auto encode_bf16 = [](const std::vector<float> & vals) {
        std::vector<char> out(vals.size() * 2u);
        for (size_t i = 0; i < vals.size(); ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &vals[i], 4);
            const uint16_t b = uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
            std::memcpy(out.data() + i * 2u, &b, 2);
        }
        return out;
    };
    auto make_f16_signs = [](uint64_t n, uint32_t seed) {
        std::vector<char> out(static_cast<size_t>(n) * 2u);
        for (uint64_t i = 0; i < n; ++i) {
            const uint32_t h = uint32_t(i * 2654435761u + seed * 40503u);
            const uint16_t bits = (h & 1u) ? 0xbc00u : 0x3c00u;  // -1.0 / +1.0 in F16
            std::memcpy(out.data() + static_cast<size_t>(i) * 2u, &bits, 2);
        }
        return out;
    };
    auto make_bytes = [](uint64_t n, uint32_t seed) {
        std::vector<char> out(static_cast<size_t>(n));
        uint32_t x = seed * 747796405u + 2891336453u;
        for (uint64_t i = 0; i < n; ++i) {
            x = x * 1664525u + 1013904223u;
            out[static_cast<size_t>(i)] = char((x >> 16) & 0xffu);
        }
        return out;
    };
    auto add_exl3_mod = [&](std::map<std::string, StEnt> & ts, const std::string & mod,
                            uint64_t rows, uint64_t cols, uint64_t words, uint32_t seed) {
        auto make_f16_small = [](uint64_t n, uint32_t s) {
            std::vector<char> out(static_cast<size_t>(n) * 2u);
            for (uint64_t i = 0; i < n; ++i) {
                const uint32_t h = uint32_t(i * 2654435761u + s * 40503u);
                const uint16_t bits = (h & 1u) ? 0xb000u : 0x3000u;  // -0.125 / +0.125 in F16
                std::memcpy(out.data() + static_cast<size_t>(i) * 2u, &bits, 2);
            }
            return out;
        };
        ts[mod + ".trellis"] = {"I16", {cols / 16u, rows / 16u, words},
                                make_bytes((cols / 16u) * (rows / 16u) * words * 2u, seed)};
        ts[mod + ".suh"] = {"F16", {cols}, make_f16_small(cols, seed + 1u)};
        ts[mod + ".svh"] = {"F16", {rows}, make_f16_small(rows, seed + 2u)};
        ts[mod + ".mul1"] = {"I32", {}, std::vector<char>(4, 0)};
    };

    constexpr uint64_t H = 384, NH = 2, NKV = 1, HD = 128, QD = NH * HD, KD = NKV * HD, FF = 384, V = 300, V_PAD = 384;
    {
        std::ofstream cfg(exl / "config.json");
        cfg << R"({"architectures":["MuseGlimmerForConditionalGeneration"],"text_config":{)"
            << R"("num_hidden_layers":2,"vocab_size":300,"max_position_embeddings":4096,)"
            << R"("hidden_size":384,"intermediate_size":384,"num_attention_heads":2,)"
            << R"("num_key_value_heads":1,"head_dim":128,"rms_norm_eps":1e-5,"post_norm_eps":1e-8,)"
            << R"("sliding_window":2048,"layer_types":["sliding_attention","full_attention"],)"
            << R"("layer_rope_theta":[500000.0,0],"qk_scale_factor":3.87,)"
            << R"("output_multiplier":0.19611613513818404,"final_logit_softcapping":20.0}})";
        std::ofstream tj(exl / "tokenizer.json");
        tj << R"({"version":"1.0","added_tokens":[{"id":298,"content":"<|eom|>","special":true},{"id":299,"content":"<|eot|>","special":true}],"post_processor":null,"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}})";
        std::ofstream tc(exl / "tokenizer_config.json");
        tc << R"({"add_bos_token":null,"bos_token":"a","eos_token":"b"})";
    }
    auto make_rot_trellis = [&](uint64_t rows, uint64_t groups, uint32_t seed) {
        constexpr uint64_t kWords = 65u;  // K=4: 1 F16 scale word + 64 payload words
        std::vector<char> out = make_bytes(rows * groups * kWords * 2u, seed);
        const uint16_t scale_half = 0x3800u;  // 0.5 in F16
        for (uint64_t r = 0; r < rows; ++r) {
            for (uint64_t g = 0; g < groups; ++g) {
                std::memcpy(out.data() + ((r * groups + g) * kWords) * 2u, &scale_half, 2);
            }
        }
        return out;
    };
    std::map<std::string, StEnt> ts;
    const std::string P = "model.language_model.";
    ts[P + "embed_tokens.trellis"] = {"I16", {V, 2u * 65u}, make_rot_trellis(V, 2u, 401u)};
    ts[P + "embed_tokens.signs"] = {"F16", {2u, 256u}, make_f16_signs(512u, 402u)};
    ts[P + "norm.weight"] = {"BF16", {H}, encode_bf16(std::vector<float>(H, 1.0f))};
    add_exl3_mod(ts, "lm_head", V_PAD, H, 32u, 410u);
    for (uint32_t l = 0; l < 2; ++l) {
        const std::string s = P + "layers." + std::to_string(l) + ".";
        const uint32_t b = 500u + l * 20u;
        ts[s + "input_layernorm.weight"] = {"BF16", {H}, encode_bf16(std::vector<float>(H, 0.05f))};
        ts[s + "post_attention_layernorm.weight"] = {"BF16", {H}, encode_bf16(std::vector<float>(H, -0.05f))};
        ts[s + "pre_feedforward_layernorm.weight"] = {"BF16", {H}, encode_bf16(std::vector<float>(H, 0.0f))};
        ts[s + "post_feedforward_layernorm.weight"] = {"BF16", {H}, encode_bf16(std::vector<float>(H, -0.1f))};
        add_exl3_mod(ts, s + "self_attn.q_proj", QD, H, 24u, b + 1u);
        add_exl3_mod(ts, s + "self_attn.k_proj", KD, H, 24u, b + 2u);
        add_exl3_mod(ts, s + "self_attn.v_proj", KD, H, 48u, b + 3u);
        add_exl3_mod(ts, s + "self_attn.gate_proj", QD, H, 24u, b + 4u);
        add_exl3_mod(ts, s + "self_attn.o_proj", H, QD, 32u, b + 5u);
        add_exl3_mod(ts, s + "mlp.gate_proj", FF, H, 24u, b + 6u);
        add_exl3_mod(ts, s + "mlp.up_proj", FF, H, 40u, b + 7u);
        add_exl3_mod(ts, s + "mlp.down_proj", H, FF, 32u, b + 8u);
    }
    {
        std::string hdr = "{";
        uint64_t off = 0;
        bool first = true;
        for (const auto & [name, t] : ts) {
            if (!first) hdr += ",";
            first = false;
            const uint64_t end = off + t.bytes.size();
            hdr += "\"" + name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
            for (size_t i = 0; i < t.shape.size(); ++i) {
                if (i) hdr += ",";
                hdr += std::to_string(t.shape[i]);
            }
            hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
            off = end;
        }
        hdr += "}";
        while ((hdr.size() % 8u) != 0u) hdr.push_back(' ');
        const uint64_t hlen = hdr.size();
        std::ofstream f(exl / "model.safetensors", std::ios::binary);
        f.write(reinterpret_cast<const char *>(&hlen), 8);
        f.write(hdr.data(), std::streamsize(hdr.size()));
        for (const auto & [_, t] : ts) {
            if (!t.bytes.empty()) f.write(t.bytes.data(), std::streamsize(t.bytes.size()));
        }
    }

    int fails = 0;
    auto check = [&](bool ok, const char * msg) {
        if (ok) return;
        std::printf("FAIL [muse15_ora_exl3] %s\n", msg);
        ++fails;
    };
    const GgufFile g = gguf_open(exl.string());
    const std::vector<uint32_t> prompt = {1u, 7u, 142u, 275u};
    auto copy_logits = [&](const muse_detail::MuseEngine & me) {
        std::vector<float> lg(V, 0.0f);
        if (cudaMemcpy(lg.data(), me.logits(), V * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            throw std::runtime_error("cudaMemcpy logits failed");
        }
        return lg;
    };
    constexpr size_t kEmbBytes = size_t(V * H * 2u);
    auto run_arm = [&](int embed_host) {
        auto eng = make_muse_engine_gguf(g, "", 512u, "", "bf16", false, {}, {}, false, 1, embed_host);
        auto & me = static_cast<muse_detail::MuseEngine &>(*eng);
        const EngineMemory rep = me.memory_report();
        const std::string tag = me.kernels();
        if (embed_host == 0) {
            check(rep.placed_embed == 0u && rep.placeable_embed == kEmbBytes, "VRAM arm reports placed_embed=0 and placeable_embed=V*H*2");
            check(tag.find("(host)") == std::string::npos, "VRAM arm kernels tag omits (host)");
        } else {
            check(rep.placed_embed == kEmbBytes && rep.placeable_embed == 0u, "host arm reports placed_embed=V*H*2 and placeable_embed=0");
            check(tag.find("(host)") != std::string::npos, "host arm kernels tag includes (host)");
        }
        std::vector<std::vector<float>> out;
        std::vector<uint32_t> prefix(prompt.begin(), prompt.end() - 1);
        if (!me.prefill_state(prefix, 0u)) {
            throw std::runtime_error("prefill_state failed");
        }
        uint32_t next = me.step(prompt.back(), uint32_t(prefix.size()), true, nullptr);
        out.push_back(copy_logits(me));
        for (uint32_t s = 0; s < 2u; ++s) {
            next = me.step(next, uint32_t(prompt.size()) + s, true, nullptr);
            out.push_back(copy_logits(me));
        }
        return out;
    };
    const auto vram = run_arm(0);
    const auto host = run_arm(1);
    check(vram.size() == 3u && host.size() == 3u, "3 logit vectors produced");
    float worst_abs = 0.0f;
    for (size_t s = 0; s < vram.size() && s < host.size(); ++s) {
        check(vram[s].size() == V && host[s].size() == V, "logit vector length == 300");
        float max_abs = 0.0f, vmin = 1e30f, vmax = -1e30f;
        int n_bad = 0;
        for (size_t i = 0; i < V; ++i) {
            const float a = vram[s][i], b = host[s][i];
            if (!std::isfinite(a) || !std::isfinite(b)) {
                ++n_bad;
            } else {
                vmin = std::min(vmin, a);
                vmax = std::max(vmax, a);
                max_abs = std::max(max_abs, std::fabs(a - b));
            }
        }
        worst_abs = std::max(worst_abs, max_abs);
        const size_t arg_a = size_t(std::max_element(vram[s].begin(), vram[s].end()) - vram[s].begin());
        const size_t arg_b = size_t(std::max_element(host[s].begin(), host[s].end()) - host[s].begin());
        check(n_bad == 0 && vmax <= 20.0f && vmin >= -20.0f && (vmax - vmin) > 0.01f,
              "logits finite, non-trivial, and within softcap");
        check(max_abs < 1e-4f && arg_a == arg_b, "VRAM vs pinned-host embed logits and argmax match");
    }
    std::printf("case %-18s worst_abs_diff=%.6g -> %s\n",
                "muse15_ora_exl3", worst_abs, fails == 0 ? "PASS" : "FAIL");
    return fails;
}

}  // namespace tqllm
