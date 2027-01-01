// tqserve engine options: --exact and the Flash-Next prefill parameters parse into EngineOptions, keep -1 (engine default) when absent,
// and reject out-of-range values.
#include "tqllm/options.hpp"
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static tqllm::EngineOptions parse(std::vector<std::string> args) {
    args.insert(args.begin(), "tqserve");
    std::vector<char *> argv; for (auto & a : args) argv.push_back(a.data());
    tqllm::EngineOptions o;
    for (int i = 1; i < int(argv.size()); ++i)
        if (!tqllm::parse_engine_option(int(argv.size()), argv.data(), i, o)) throw std::invalid_argument("not an engine option: " + args[size_t(i)]);
    return o;
}
static bool throws(std::vector<std::string> args) {
    try { parse(std::move(args)); } catch (const std::exception &) { return true; }
    return false;
}

int main() {
    int fail = 0;
    auto expect = [&](bool ok, const char * what) { if (!ok) { std::printf("FAIL %s\n", what); ++fail; } };
    const auto d = parse({});
    expect(d.prefill_borrow.empty() && d.prefill_chunk == -1 && d.prefill_sub == -1 && d.prefill_stage == -1 && d.prefill_reserve_mb == -1 &&
           d.prefill_arena_mb == -1 && d.dense_cache_mb == -1, "defaults stay -1 (engine default)");
    const auto o = parse({"--prefill-chunk", "16384", "--prefill-sub", "1024", "--prefill-stage", "96", "--prefill-reserve-mb", "5500",
                          "--prefill-arena-mb", "4000", "--dense-cache-mb", "0"});
    expect(o.prefill_chunk == 16384, "--prefill-chunk");
    expect(o.prefill_sub == 1024, "--prefill-sub");
    expect(o.prefill_stage == 96, "--prefill-stage");
    expect(o.prefill_reserve_mb == 5500, "--prefill-reserve-mb");
    expect(o.prefill_arena_mb == 4000, "--prefill-arena-mb");
    expect(o.dense_cache_mb == 0, "--dense-cache-mb 0 turns the cache off");
    expect(parse({"--prefill-borrow", "auto"}).prefill_borrow == "auto" && parse({"--prefill-borrow", "12"}).prefill_borrow == "12", "--prefill-borrow all|auto|N");
    expect(throws({"--prefill-borrow", "some"}), "bad borrow value rejected");
    expect(d.ablate.empty() && parse({"--ablate", "dirs.tqab"}).ablate == "dirs.tqab" && throws({"--ablate", ""}) && throws({"--ablate"}),
           "--ablate FILE (Flash-Next directional ablation; absent: off)");
    expect(parse({"--kv", "q8"}).kv_format() == "q8/q8" && parse({"-ctk", "q8_0", "-ctv", "q8_0"}).kv_format() == "q8/q8",
           "--kv q8 and -ctk/-ctv q8_0: the rotated int8 cache on K and V (QSA rows; issue #60)");
    {   // --split layer over N ranks: --tp-world in any order with --tp-rank (alone: two ranks); --split-at takes a list
        const auto a = parse({"--tp-world", "3", "--tp-rank", "2"}), b = parse({"--tp-rank", "2", "--tp-world", "3"}), c = parse({"--tp-rank", "1"});
        expect(a.tp_world == 3 && a.tp_rank == 2 && b.tp_world == 3 && b.tp_rank == 2, "--tp-world before or after --tp-rank");
        expect(c.tp_world == 2, "--tp-rank alone: two ranks");
        expect(parse({"--split-at", "20,44"}).split_at == std::vector<uint32_t>({20, 44}) && parse({"--split-at", "40"}).split_at == std::vector<uint32_t>({40}),
               "--split-at list");
        expect(parse({}).split_at.empty(), "--split-at default: by free memory");
        expect(throws({"--tp-world", "1"}) && throws({"--split-at", "20,x"}), "bad --tp-world / --split-at rejected");
    }
    expect(d.prompt_cache_or(true) && !d.prompt_cache_or(false) && !parse({"--prompt-cache", "off"}).prompt_cache_or(true) &&
           parse({"--prompt-cache", "on"}).prompt_cache_or(false), "--prompt-cache given wins over an engine's default");
    expect(throws({"--prefill-chunk", "100"}), "--prefill-chunk below 256 rejected");
    expect(throws({"--prefill-sub", "8"}), "--prefill-sub below 16 rejected");
    expect(throws({"--prefill-stage", "0"}), "--prefill-stage below 1 rejected");
    expect(d.exact && !d.exact_strict, "--exact defaults to on (not strict)");
    expect(parse({"--exact", "on"}).exact && !parse({"--exact", "on"}).exact_strict, "--exact on");
    expect(!parse({"--exact", "off"}).exact && !parse({"--exact", "off"}).exact_strict, "--exact off");
    expect(parse({"--exact", "strict"}).exact && parse({"--exact", "strict"}).exact_strict, "--exact strict");
    expect(parse({"--exact", "strict", "--exact", "on"}).exact && !parse({"--exact", "strict", "--exact", "on"}).exact_strict,
           "--exact on after strict clears exact_strict");
    expect(!parse({"--exact", "strict", "--exact", "off"}).exact && !parse({"--exact", "strict", "--exact", "off"}).exact_strict,
           "--exact off after strict clears exact and exact_strict");
    expect(throws({"--exact", "fast"}) && throws({"--mode", "exact"}) && throws({"--allow-inexact"}), "unknown values / old options rejected");
    expect(d.draft_history == -1 && parse({"--draft-history", "on"}).draft_history == 1 &&
           parse({"--draft-history", "off"}).draft_history == 0 && throws({"--draft-history", "auto"}),
           "--draft-history on|off, -1 (follows --exact) when absent");
    expect(d.dense_bits == 8 && parse({"--exact", "off", "--dense-bits", "4"}).dense_bits == 4 &&
           parse({"--exact", "off", "--dense-bits", "6"}).dense_bits == 6 &&
           parse({"--dense-bits", "8"}).dense_bits == 8, "--dense-bits 8|6|4 (default 8)");
    expect(throws({"--dense-bits", "3"}) && throws({"--dense-bits", "16"}), "--dense-bits only 8, 6, or 4");
    expect(d.expert_kernels == -1 && parse({"--expert-kernels", "auto"}).expert_kernels == -1 &&
           parse({"--expert-kernels", "tensor"}).expert_kernels == 1 && parse({"--expert-kernels", "warp"}).expert_kernels == 0,
           "--expert-kernels auto|tensor|warp (default auto)");
    expect(throws({"--expert-kernels", "mma"}) && throws({"--expert-kernels", ""}), "--expert-kernels only auto, tensor or warp");
    // --exact on conflicts: listed and warned; the asked options win (no question, no stop)
    static const char * (*no_env)(const char *) = [](const char *) -> const char * { return nullptr; };
    static const char * (*cpu_miss)(const char *) = [](const char * n) -> const char * { return std::strcmp(n, "TQFN_CPU_MISS") ? nullptr : "4"; };
    static const char * (*mxfp8_on)(const char *) = [](const char * n) -> const char * { return std::strcmp(n, "TQFN_PREFILL_MXFP8") ? nullptr : "1"; };
    static const char * (*mxfp8_off)(const char *) = [](const char * n) -> const char * { return std::strcmp(n, "TQFN_PREFILL_MXFP8") ? nullptr : "0"; };
    static const char * (*fn_kv_q8)(const char *) = [](const char * n) -> const char * { return std::strcmp(n, "TQFN_KV") ? nullptr : "qsa-q8"; };
    static const char * (*fn_kv_bf16)(const char *) = [](const char * n) -> const char * { return std::strcmp(n, "TQFN_KV") ? nullptr : "bf16"; };
    static const char * (*fn_kv_bf16_pair)(const char *) = [](const char * n) -> const char * { return std::strcmp(n, "TQFN_KV") ? nullptr : "bf16/bf16"; };
    static const char * (*fn_kv_f16_bf16)(const char *) = [](const char * n) -> const char * { return std::strcmp(n, "TQFN_KV") ? nullptr : "f16/bf16"; };
    expect(tqllm::exact_conflicts(parse({}), false, false, no_env).empty(), "exact alone: no conflict");
    expect(tqllm::exact_conflicts(parse({"--kv", "bf16/bf16"}), true, false, no_env).empty() &&
           tqllm::exact_conflicts(parse({"--kv", "f16/bf16"}), true, false, no_env).empty() &&
           tqllm::exact_conflicts(parse({"--kv", "f16"}), true, false, no_env).empty(),
           "exact + canonical BF16 aliases: no conflict");
    expect(tqllm::exact_conflicts(parse({"--exact", "off", "--prefill-int8", "on"}), false, false, no_env).empty(), "--exact off: never a conflict");
    expect(tqllm::exact_conflicts(parse({"--prefill-int8", "on"}), false, false, no_env).size() == 1, "exact + --prefill-int8 on");
    expect(tqllm::exact_conflicts(parse({"-ctk", "q8"}), false, false, no_env).size() == 1, "exact + lossy KV");
    expect(tqllm::exact_conflicts(parse({"--kv-compact", "4"}), false, false, no_env).size() == 1 &&
           tqllm::exact_conflicts(parse({"--kv-compact", "0"}), false, false, no_env).empty(),
           "exact + --kv-compact > 0");
    expect(tqllm::exact_conflicts(parse({"--qsa-from", "16384"}), false, false, no_env).size() == 1 &&
           tqllm::exact_conflicts(parse({"--qsa-from", "off"}), false, false, no_env).empty() &&
           tqllm::exact_conflicts(parse({"--qsa-from", "16384"}), true, false, no_env, 1, /*native_qsa=*/true).empty(),
           "exact + --qsa-from N conflicts on dense models, not on native-QSA models");
    expect(tqllm::exact_conflicts(parse({"--turn-chunks", "fast"}), false, false, no_env).size() == 1 &&
           tqllm::exact_conflicts(parse({"--turn-chunks", "exact"}), false, false, no_env).empty(),
           "exact + --turn-chunks fast vs exact");
    expect(tqllm::exact_conflicts(parse({"--draft-history", "on"}), false, false, no_env).size() == 1 &&
           tqllm::exact_conflicts(parse({"--draft-history", "off"}), false, false, no_env).empty(),
           "exact + --draft-history on vs off");
    expect(tqllm::exact_conflicts(parse({}), true, false, cpu_miss).size() == 1 &&
           tqllm::exact_conflicts(parse({}), false, false, cpu_miss).empty(), "TQFN_* only for Flash-Next");
    static const char * mxfp8_word = nullptr;
    static const char * (*mxfp8_words)(const char *) = [](const char * n) -> const char * { return std::strcmp(n, "TQFN_PREFILL_MXFP8") ? nullptr : mxfp8_word; };
    for (const char * w : {"on", "true", "yes", "ON"}) {
        mxfp8_word = w;
        expect(tqllm::exact_conflicts(parse({}), true, false, mxfp8_words).size() == 1, "TQFN_PREFILL_MXFP8 on / true / yes conflicts like 1");
    }
    for (const char * w : {"off", "false", "no", ""}) {
        mxfp8_word = w;
        expect(tqllm::exact_conflicts(parse({}), true, false, mxfp8_words).empty(), "TQFN_PREFILL_MXFP8 off / false / no does not conflict");
    }
    expect(tqllm::exact_conflicts(parse({}), true, false, mxfp8_on).size() == 1 &&
           tqllm::exact_conflicts(parse({}), true, false, mxfp8_off).empty() &&
           tqllm::exact_conflicts(parse({}), false, false, mxfp8_on).empty(),
           "TQFN_PREFILL_MXFP8=1 conflicts on Flash-Next, =0 or other engines do not");
    // the same parsing as the engine: "1x" switches nothing on there, 4294967296 (0 as a 32-bit int) switches INT8 on
    static const char * raw = nullptr;
    static const char * (*approx)(const char *) = [](const char * n) -> const char * { return std::strcmp(n, "TQFN_KV") ? raw : nullptr; };
    for (const char * off : {"", "0", "1x", "-1", "bad"}) {
        raw = off;
        expect(tqllm::exact_conflicts(parse({}), true, false, approx).empty(), "unset, zero or invalid TQFN_* integers do not conflict");
    }
    for (const char * on : {"1", " 2 ", "+4", "4294967296"}) {
        raw = on;
        expect(tqllm::exact_conflicts(parse({}), true, false, approx).size() == 4, "every positive TQFN_* integer conflicts");
    }
    expect(tqllm::exact_conflicts(parse({}), true, false, fn_kv_q8).size() == 1 &&
           tqllm::exact_conflicts(parse({}), true, false, fn_kv_bf16).empty() &&
           tqllm::exact_conflicts(parse({}), true, false, fn_kv_bf16_pair).empty() &&
           tqllm::exact_conflicts(parse({}), true, false, fn_kv_f16_bf16).empty() &&
           tqllm::exact_conflicts(parse({}), false, false, fn_kv_q8).empty(),
           "TQFN_KV lossy only for Flash-Next");
    expect(tqllm::exact_conflicts(parse({"--prompt-cache", "on"}), true, false, no_env, 4).empty() &&
           tqllm::exact_conflicts(parse({"--prompt-cache", "on"}), true, false, no_env, 1).empty(),
           "Flash-Next prompt cache: no --exact conflict (owner 11-18: a reused turn equals a fresh read up to the reuse point)");
    expect(tqllm::exact_conflicts(parse({}), false, true, no_env).size() == 1, "engine without an exact path");
    expect(tqllm::exact_strict_error("m.gguf", {}).empty(), "exact_strict_error empty when no conflicts");
    {
        const auto c = tqllm::exact_conflicts(parse({"--exact", "strict", "--kv", "q8", "--qsa-from", "16384"}), false, true, no_env);
        const std::string msg = tqllm::exact_strict_error("m.gguf", c);
        expect(c.size() == 3 && msg.find("--exact strict refused to load m.gguf") != std::string::npos &&
               msg.find("KV q8/q8") != std::string::npos && msg.find("--qsa-from 16384") != std::string::npos &&
               msg.find("no exact path") != std::string::npos,
               "exact_strict_error lists every conflict and names --exact strict");
    }
    expect(!tqllm::tail_prefill_reuse(parse({})), "Metal tail prefill: off under --exact on");
    expect(tqllm::tail_prefill_reuse(parse({"--prompt-cache", "on"})), "Metal tail prefill: --prompt-cache on asks for it");
    expect(tqllm::tail_prefill_reuse(parse({"--exact", "off"})), "Metal tail prefill: on with --exact off");
    std::ostringstream err;
    tqllm::warn_exact_conflicts(tqllm::exact_conflicts(parse({"--prefill-int8", "on"}), false, false, no_env), err);
    expect(err.str().find("WARN --exact on with --prefill-int8 on") != std::string::npos &&
           err.str().find("the asked option wins") != std::string::npos, "the warning names the option and who wins");
    expect(d.graph_keep_mb == 384 && parse({"--graph-keep-mb", "128"}).graph_keep_mb == 128 &&
           parse({"--graph-keep-mb", "0"}).graph_keep_mb == 0, "--graph-keep-mb (384 default, 0 = by count only)");
    expect(throws({"--graph-keep-mb", "-1"}), "negative --graph-keep-mb rejected");
    expect(!d.embed_host && !d.embed_host_set && !d.head_host, "--embed-host / --head-host default off (the fit decides)");
    expect(parse({"--embed-host", "on"}).embed_host && parse({"--embed-host", "on"}).embed_host_set &&
           !parse({"--embed-host", "off"}).embed_host && parse({"--embed-host", "off"}).embed_host_set,
           "--embed-host on|off sets embed_host_set");
    expect(parse({"--head-host", "on"}).head_host && !parse({"--head-host", "off"}).head_host, "--head-host on|off");
    expect(throws({"--head-host", "yes"}) && throws({"--embed-host"}), "--head-host / --embed-host need on or off");
    expect(!d.gdn_state_f16 && parse({"--gdn-state", "f16"}).gdn_state_f16 && !parse({"--gdn-state", "f32"}).gdn_state_f16,
           "--gdn-state f32|f16 (f32 default)");
    expect(throws({"--gdn-state", "bf16"}), "--gdn-state needs f32 or f16");
    expect(!tqllm::exact_conflicts(parse({"--gdn-state", "f16"}), false, false, no_env).empty(), "--gdn-state f16 is not exact");
    expect(throws({"--prefill-reserve-mb", "-5"}), "negative --prefill-reserve-mb rejected");
    expect(throws({"--prefill-chunk"}), "missing value rejected");
    expect(!d.reduced_context_consented && d.fit_lossy,
           "reduced_context_consented defaults to false until explicitly consented");
    expect(parse({"--allow-reduced-context"}).reduced_context_consented,
           "--allow-reduced-context sets reduced_context_consented=true");
    expect(parse({"-fitl", "on"}).reduced_context_consented &&
           parse({"--fit-lossy", "on"}).reduced_context_consented,
           "explicit -fitl on / --fit-lossy on sets reduced_context_consented=true");
    expect(!parse({"--allow-reduced-context", "-fitl", "off"}).reduced_context_consented,
           "-fitl off clears reduced_context_consented");
    expect(d.dense_quant == "off" &&
           parse({"--dense-quant", "off"}).dense_quant == "off" &&
           parse({"--dense-quant", "q8_0"}).dense_quant == "q8_0" &&
           parse({"--dense-quant", "fp8"}).dense_quant == "fp8" &&
           parse({"--dense-quant", "nvfp4"}).dense_quant == "nvfp4" &&
           parse({"--dense-quant", "auto"}).dense_quant == "auto",
           "--dense-quant off|q8_0|fp8|nvfp4|auto");
    expect(throws({"--dense-quant", "q4_k"}) && throws({"--dense-quant"}), "--dense-quant invalid rejected");
    expect(tqllm::exact_conflicts(parse({"--dense-quant", "nvfp4"}), false, false, no_env).size() == 1 &&
           tqllm::exact_conflicts(parse({"--dense-quant", "fp8"}), false, false, no_env).size() == 1,
           "exact + --dense-quant != off");
    expect(!d.kv_unified && parse({"--kv-unified"}).kv_unified && parse({"-kvu"}).kv_unified, "--kv-unified / -kvu");
    expect(tqllm::kv_unified_error("muse", false, true).find("muse") != std::string::npos &&
           tqllm::kv_unified_error("muse", false, false).empty() && tqllm::kv_unified_error("flashnext", true, true).empty(),
           "--kv-unified: refused only by an engine whose slots cannot share a context");
    expect(tqllm::lora_error(1, 1).empty() && tqllm::lora_error(0, 0).empty() && tqllm::lora_error(2, 0).empty() &&
           tqllm::lora_error(2, 1).empty() && !tqllm::lora_error(0, 1).empty() && !tqllm::lora_error(1, 2).empty(),
           "--lora: a file with adapters of its own (tqSense modes) takes more of them; an engine that loads none refuses");
    std::printf(fail ? "ENGINE_OPTIONS FAIL\n" : "ENGINE_OPTIONS PASS\n");
    return fail ? 1 : 0;
}
