// Unit tests for multi-family incremental prompt encoding (tools/serve/prompt_cache_encode.hpp):
// ChatML, Mistral/NemoChonk Tekken tool loops, DeepSeek-V4.1, GLM-5, Muse, Gemma 2/3/4,
// literal_ranges normalization/safety, LCP divergence fallback, spanning/swallowed specials,
// per-load Tokenizer generation invalidation, real GGUF parity (Tekken, Nanbeige SPM, Gemma 4),
// concurrent multi-threaded safety, and find_turn_opener_before header validation.
#include "prompt_cache_encode.hpp"
#include "platform/os_file.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string & what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}

// Independent reference overlap test (does NOT call tqserve::in_literal_range) matching Tokenizer::encode semantics.
bool raw_overlaps_literal(const std::vector<std::pair<size_t, size_t>> * lit, size_t text_size, size_t pos, size_t len) {
    if (!lit || lit->empty()) return false;
    const size_t end = pos + len;
    for (const auto & [b, e] : *lit) {
        const size_t lo = std::min(b, text_size);
        const size_t hi = std::min(e, text_size);
        if (lo < hi && lo < end && hi > pos) return true;
    }
    return false;
}

struct MultiTok {
    std::vector<std::pair<std::string, uint32_t>> specials;
    mutable size_t encoded_bytes = 0;

    uint32_t special_id(const std::string & s) const {
        for (const auto & [k, id] : specials) {
            if (k == s) return id;
        }
        return ~0u;
    }

    std::vector<uint32_t> encode(const std::string & s, tqllm::Tokenizer::Specials,
                                 std::vector<std::pair<uint32_t, uint32_t>> *,
                                 const std::vector<std::pair<size_t, size_t>> * lit) const {
        encoded_bytes += s.size();
        std::vector<uint32_t> out;
        for (size_t i = 0; i < s.size();) {
            size_t best_len = 0;
            uint32_t best_id = ~0u;
            for (const auto & [sp, id] : specials) {
                if (sp.size() > best_len && i + sp.size() <= s.size() &&
                    s.compare(i, sp.size(), sp) == 0 && !raw_overlaps_literal(lit, s.size(), i, sp.size())) {
                    best_len = sp.size();
                    best_id = id;
                }
            }
            if (best_len > 0) {
                out.push_back(best_id);
                i += best_len;
            } else {
                out.push_back(uint32_t(static_cast<unsigned char>(s[i])));
                ++i;
            }
        }
        return out;
    }
};

struct GgufWriter {
    std::string body;
    uint64_t n = 0;
    template <class T> static void put(std::string & s, T v) { s.append(reinterpret_cast<const char *>(&v), sizeof(v)); }
    static void str(std::string & s, const std::string & x) { put<uint64_t>(s, x.size()); s += x; }
    void kv_str(const std::string & k, const std::string & v) { str(body, k); put<uint32_t>(body, 8); str(body, v); ++n; }
    void kv_u32(const std::string & k, uint32_t v) { str(body, k); put<uint32_t>(body, 4); put<uint32_t>(body, v); ++n; }
    void kv_strs(const std::string & k, const std::vector<std::string> & v) {
        str(body, k); put<uint32_t>(body, 9); put<uint32_t>(body, 8); put<uint64_t>(body, v.size());
        for (const auto & x : v) str(body, x);
        ++n;
    }
    void kv_i32s(const std::string & k, const std::vector<int32_t> & v) {
        str(body, k); put<uint32_t>(body, 9); put<uint32_t>(body, 5); put<uint64_t>(body, v.size());
        for (auto x : v) put<int32_t>(body, x);
        ++n;
    }
    void write(const std::filesystem::path & path) const {
        std::string h = "GGUF";
        put<uint32_t>(h, 3);
        put<uint64_t>(h, 0);
        put<uint64_t>(h, n);
        std::ofstream(path, std::ios::binary) << h << body;
    }
};

}  // namespace

int main() {
    // 1. ChatML: literal_ranges preservation, prefix invalidation, and 10-chat multi-turn replacement (>16 entries without replace).
    {
        MultiTok tok{{{"<|im_start|>", 1000u}}};
        const std::string body(5000, 'a');
        const std::string user_lit = "hello <|im_start|> literal";
        const std::string t1 = "<|im_start|>user\n" + body + user_lit + "<|im_end|>\n<|im_start|>assistant\n";
        const size_t lit1_beg = std::string("<|im_start|>user\n").size() + body.size();
        const std::vector<std::pair<size_t, size_t>> lr1 = {{lit1_beg, lit1_beg + user_lit.size()}};
        const auto ref1 = tok.encode(t1, tqllm::Tokenizer::Specials::all, nullptr, &lr1);
        tok.encoded_bytes = 0;
        const auto cached1 = tqserve::encode_prompt_cached_with(tok, t1, &lr1);
        check(cached1 == ref1, "ChatML: turn 1 with literal <|im_start|> matches uncached");
        check(tok.encoded_bytes == t1.size(), "ChatML: cold turn 1 populates cache");

        const std::string user2 = "follow up";
        const std::string t2 = t1 + "ok<|im_end|>\n<|im_start|>user\n" + user2 + "<|im_end|>\n<|im_start|>assistant\n";
        const size_t lit2_beg = t1.size() + std::string("ok<|im_end|>\n<|im_start|>user\n").size();
        const std::vector<std::pair<size_t, size_t>> lr2 = {lr1[0], {lit2_beg, lit2_beg + user2.size()}};
        const auto ref2 = tok.encode(t2, tqllm::Tokenizer::Specials::all, nullptr, &lr2);
        tok.encoded_bytes = 0;
        const auto cached2 = tqserve::encode_prompt_cached_with(tok, t2, &lr2);
        check(cached2 == ref2, "ChatML: turn 2 reuses prefix and preserves literal_ranges");
        check(tok.encoded_bytes < 256, "ChatML: turn 2 encodes suffix only (< 256 B)");

        const std::vector<std::pair<size_t, size_t>> lr2_diff = {{0, lit1_beg + user_lit.size()}, lr2[1]};
        const auto ref2d = tok.encode(t2, tqllm::Tokenizer::Specials::all, nullptr, &lr2_diff);
        const auto cached2d = tqserve::encode_prompt_cached_with(tok, t2, &lr2_diff);
        check(cached2d == ref2d, "ChatML: differing literal_ranges in prefix mismatches safely");

        // 10 chats x 2 turns = 20 encodes (> kMaxCacheEntries=16): only prefix replacement keeps chat0 warm!
        for (int c = 0; c < 10; ++c) {
            const std::string sys = "<|im_start|>user\nchat" + std::to_string(c) + " " + body + "<|im_end|>\n<|im_start|>assistant\n";
            const std::string turn2 = sys + "reply<|im_end|>\n<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n";
            (void) tqserve::encode_prompt_cached_with(tok, sys, nullptr);
            (void) tqserve::encode_prompt_cached_with(tok, turn2, nullptr);
        }
        const std::string chat0_turn3 = "<|im_start|>user\nchat0 " + body +
            "<|im_end|>\n<|im_start|>assistant\nreply<|im_end|>\n<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\nyes<|im_end|>\n";
        const auto ref_c0 = tok.encode(chat0_turn3, tqllm::Tokenizer::Specials::all, nullptr, nullptr);
        tok.encoded_bytes = 0;
        const auto hit_c0 = tqserve::encode_prompt_cached_with(tok, chat0_turn3, nullptr);
        check(hit_c0 == ref_c0, "ChatML: 10 active multi-turn chats preserve exact parity");
        check(tok.encoded_bytes < 256, "ChatML: prefix replacement keeps chat0 warm across 10 chats (20 turns)");
    }

    // 2. Mistral / NemoChonk Tekken agentic tool loop: exact [/TOOL_RESULTS] cut without new [INST],
    // literal tag preservation, and mid-prompt edit fallback to earlier [/INST] cut via LCP.
    {
        MultiTok mtok{{{"[INST]", 3u}, {"[/INST]", 4u}, {"[TOOL_RESULTS]", 6u}, {"[/TOOL_RESULTS]", 7u}, {"</s>", 2u}}};
        const std::string pad(5000, 'x');
        const std::string lit_tool = "output with [INST] and [/TOOL_RESULTS] literally";
        std::string turn1 = "<s>[INST]task " + pad + "[/INST][THINK]plan[/THINK][TOOL_CALLS]ls</s>[TOOL_RESULTS]";
        const size_t l1_b = turn1.size();
        turn1 += lit_tool;
        const size_t l1_e = turn1.size();
        turn1 += "[/TOOL_RESULTS]";
        const std::vector<std::pair<size_t, size_t>> mlr1 = {{l1_b, l1_e}};
        const auto mref1 = mtok.encode(turn1, tqllm::Tokenizer::Specials::all, nullptr, &mlr1);
        mtok.encoded_bytes = 0;
        const auto mc1 = tqserve::encode_prompt_cached_with(mtok, turn1, &mlr1);
        check(mc1 == mref1 && mtok.encoded_bytes == turn1.size(),
              "Tekken: cold turn 1 with literal tool tags matches uncached");

        const std::string suffix2 = "[THINK]next[/THINK][TOOL_CALLS]cat</s>[TOOL_RESULTS]file content [INST][/TOOL_RESULTS]";
        const std::string turn2 = turn1 + suffix2;
        const size_t l2_b = turn1.size() + std::string("[THINK]next[/THINK][TOOL_CALLS]cat</s>[TOOL_RESULTS]").size();
        const size_t l2_e = l2_b + std::string("file content [INST]").size();
        const std::vector<std::pair<size_t, size_t>> mlr2 = {mlr1[0], {l2_b, l2_e}};
        const auto mref2 = mtok.encode(turn2, tqllm::Tokenizer::Specials::all, nullptr, &mlr2);
        mtok.encoded_bytes = 0;
        const auto mc2 = tqserve::encode_prompt_cached_with(mtok, turn2, &mlr2);
        const size_t want_suf = std::string("[/TOOL_RESULTS]").size() + suffix2.size();
        check(mc2 == mref2, "Tekken: tool-loop turn 2 matches uncached bit-exactly");
        check(mtok.encoded_bytes == want_suf, "Tekken: tool-loop turn 2 cuts exactly at [/TOOL_RESULTS]");

        const std::string div_tail = "[/INST][THINK]other[/THINK]done</s>[INST]new[/INST]";
        const std::string turn2_div = "<s>[INST]task " + pad + div_tail;
        const auto mref_div = mtok.encode(turn2_div, tqllm::Tokenizer::Specials::all, nullptr, nullptr);
        mtok.encoded_bytes = 0;
        const auto mc_div = tqserve::encode_prompt_cached_with(mtok, turn2_div, nullptr);
        check(mc_div == mref_div && mtok.encoded_bytes == div_tail.size(),
              "Tekken: mid-prompt edit falls back cleanly to exact [/INST] cut");
    }

    // 3. DeepSeek-V4.1, GLM-5, Muse, Gemma 4, and Gemma 2/3 multi-turn prefix reuse.
    {
        const std::string pad(5000, 'z');
        struct FamilyCase {
            const char * name;
            std::vector<std::pair<std::string, uint32_t>> specials;
            std::string t1;
            std::string delta;
        };
        const FamilyCase cases[] = {
            {"DeepSeek-V4.1",
             {{"<\xEF\xBD\x9C" "User\xEF\xBD\x9C>", 128803u},
              {"<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>", 128804u},
              {"<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>", 1u}},
             "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>" + pad + "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>",
             "answer<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>"
             "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>next<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>"},
            {"GLM-5",
             {{"<|user|>", 151336u}, {"<|assistant|>", 151337u}, {"<|observation|>", 151338u}},
             "<|user|>" + pad + "<|assistant|>",
             "call<|observation|>res<|assistant|>"},
            {"Muse",
             {{"<|start|>", 200005u}},
             "<|start|>user<|message|>" + pad + "<|eot|><|start|>assistant",
             " to=user<|message|>hi<|eot|><|start|>user<|message|>next<|eot|><|start|>assistant"},
            {"Gemma-4",
             {{"<|turn>", 105u}},
             "<|turn>user\n" + pad + "<turn|>\n<|turn>model\n",
             "ok<turn|>\n<|turn>user\nnext<turn|>\n<|turn>model\n"},
            {"Gemma-2/3",
             {{"<start_of_turn>", 106u}},
             "<start_of_turn>user\n" + pad + "<end_of_turn>\n<start_of_turn>model\n",
             "ok<end_of_turn>\n<start_of_turn>user\nnext<end_of_turn>\n<start_of_turn>model\n"},
        };
        for (const auto & c : cases) {
            MultiTok ftok{c.specials};
            const auto r1 = ftok.encode(c.t1, tqllm::Tokenizer::Specials::all, nullptr, nullptr);
            ftok.encoded_bytes = 0;
            const auto c1 = tqserve::encode_prompt_cached_with(ftok, c.t1, nullptr);
            check(c1 == r1, std::string(c.name) + ": turn 1 exact");
            const std::string t2 = c.t1 + c.delta;
            const auto r2 = ftok.encode(t2, tqllm::Tokenizer::Specials::all, nullptr, nullptr);
            ftok.encoded_bytes = 0;
            const auto c2 = tqserve::encode_prompt_cached_with(ftok, t2, nullptr);
            check(c2 == r2 && ftok.encoded_bytes < 256, std::string(c.name) + ": turn 2 reuses cached prefix");
        }
    }

    // 4. Mock fail-closed tests: swallowed </s> inside </s>extra alongside real </s> in the same uncached suffix,
    // duplicate cut-tag ID collision (both excluded), and tag_ids change at same address.
    {
        MultiTok swtok{{{"[INST]", 3u}, {"</s>", 2u}, {"</s>extra", 99u}}};
        const std::string pad(5000, 'm');
        // Both swallowed "</s>extra" and real "</s>" appear after "[INST]mid" -> 2 spellings vs 1 token ID triggers fail-closed!
        const std::string tail = "[INST]mid</s>extra</s>tail";
        const std::string t1 = "[INST]" + pad + tail;
        const auto r1 = swtok.encode(t1, tqllm::Tokenizer::Specials::all, nullptr, nullptr);
        const auto c1 = tqserve::encode_prompt_cached_with(swtok, t1, nullptr);
        check(c1 == r1, "swallowed tag: turn 1 with both </s>extra and </s> exact");
        const std::string t2 = t1 + "reply";
        const auto r2 = swtok.encode(t2, tqllm::Tokenizer::Specials::all, nullptr, nullptr);
        swtok.encoded_bytes = 0;
        const auto c2 = tqserve::encode_prompt_cached_with(swtok, t2, nullptr);
        // Must cut at "[INST]mid" (not at </s>), proving </s> cuts were discarded by the mismatch guard.
        check(c2 == r2 && swtok.encoded_bytes == tail.size() + 5u,
              "swallowed tag: mismatched </s> count fails closed while [INST] cut still hits");

        // Duplicate IDs across two cut tags ([INST] and [/INST] both -> 300) must disable BOTH tags safely.
        MultiTok duptok{{{"[INST]", 300u}, {"[/INST]", 300u}, {"[INST]x", 301u}}};
        const std::string dt = pad + "[/INST]z[INST]x";
        const auto dr1 = duptok.encode(dt, tqllm::Tokenizer::Specials::all, nullptr, nullptr);
        const auto dc1 = tqserve::encode_prompt_cached_with(duptok, dt, nullptr);
        const auto dc2 = tqserve::encode_prompt_cached_with(duptok, dt, nullptr);
        check(dc1 == dr1 && dc2 == dr1, "duplicate cut-tag IDs: both colliding tags excluded safely");
    }

    // 5. Real GGUF Tokenizer parity & hardening:
    //    - Spanning special S = a</s>b across cut_byte (append 'b' and literal-mask removal on 'b')
    //    - Unnormalized literal_ranges (unsorted, overlapping sorted-by-first, inverted, empty, OOB)
    //    - Same-address reload with UNCHANGED cut-tag IDs but changed ordinary vocabulary
    //    - Nanbeige SPM (plain text at from==0 -> at_start==true, merges, literal_ranges)
    //    - Tekken (merges, boundary-touching literal_ranges, new suffix literal_ranges)
    //    - Gemma 4 (spm_bpe_)
    //    - Multi-threaded concurrent encode_prompt_cached stress test
    {
        const auto dir = std::filesystem::temp_directory_path() /
                         ("tqllm-pce-" + std::to_string(tqllm::os::process_id()));
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        struct Cleanup {
            std::filesystem::path d;
            ~Cleanup() { std::error_code ec; std::filesystem::remove_all(d, ec); }
        } cleanup{dir};

        // 5a. Spanning special `a</s>b` across cut_byte (both text-append and literal-unmask) + prefix special `</s>x`.
        {
            GgufWriter w;
            w.kv_str("general.architecture", "qwen2");
            w.kv_str("tokenizer.ggml.model", "gpt2");
            w.kv_str("tokenizer.ggml.pre", "qwen2");
            w.kv_strs("tokenizer.ggml.tokens", {"a", "b", "x", "z", "<", "/", "s", ">", "</s>", "a</s>b", "[INST]"});
            w.kv_i32s("tokenizer.ggml.token_type", {1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3});
            w.kv_strs("tokenizer.ggml.merges", {});
            w.kv_u32("tokenizer.ggml.eos_token_id", 8);
            const auto p = dir / "span.gguf";
            w.write(p);
            tqllm::Tokenizer tok;
            tok.load(p.string());
            check(!tok.is_safe_cut_special("</s>") && tok.is_safe_cut_special("[INST]"),
                  "is_safe_cut_special: rejects </s> inside a</s>b while keeping [INST]");
            const std::string base = std::string(5000, 'x') + "a</s>";
            const std::string t1 = base + "z";
            const std::string t2 = base + "b";
            check(tqserve::encode_prompt_cached(tok, t1, nullptr) == tok.encode(t1),
                  "spanning special a</s>b: turn 1 exact");
            check(tqserve::encode_prompt_cached(tok, t2, nullptr) == tok.encode(t2),
                  "spanning special a</s>b: turn 2 appending 'b' matches uncached atomically");
            // Literal-mask removal on 'b': Turn 1 blocks a</s>b via literal on 'b', Turn 2 unmasks 'b'.
            const std::vector<std::pair<size_t, size_t>> lit_b = {{t2.size() - 1, t2.size()}};
            check(tqserve::encode_prompt_cached(tok, t2, &lit_b) ==
                      tok.encode(t2, tqllm::Tokenizer::Specials::all, nullptr, &lit_b),
                  "spanning special a</s>b: literal-masked 'b' exact");
            check(tqserve::encode_prompt_cached(tok, t2, nullptr) == tok.encode(t2),
                  "spanning special a</s>b: unmasking 'b' matches uncached atomically");
        }

        // 5b. Unnormalized literal_ranges (unsorted, overlapping sorted-by-first, inverted, empty, OOB) vs real Tokenizer.
        {
            GgufWriter w;
            w.kv_str("general.architecture", "qwen2");
            w.kv_str("tokenizer.ggml.model", "gpt2");
            w.kv_str("tokenizer.ggml.pre", "qwen2");
            w.kv_strs("tokenizer.ggml.tokens", {"a", "b", "[", "]", "I", "N", "S", "T", "[INST]"});
            w.kv_i32s("tokenizer.ggml.token_type", {1, 1, 1, 1, 1, 1, 1, 1, 3});
            w.kv_strs("tokenizer.ggml.merges", {});
            w.kv_u32("tokenizer.ggml.eos_token_id", 8);
            const auto p = dir / "unnorm.gguf";
            w.write(p);
            tqllm::Tokenizer tok;
            tok.load(p.string());
            const std::string t = std::string(5000, 'a') + "[INST]b[INST]a[INST]b";
            // Populate cache with canonical cut at 5000.
            check(tqserve::encode_prompt_cached(tok, t, nullptr) == tok.encode(t), "unnorm: baseline exact");
            // Overlapping sorted-by-first {{100, 5015}, {200, 300}}, unsorted, inverted {5010, 5005}, empty {5001, 5001}, OOB.
            const std::vector<std::vector<std::pair<size_t, size_t>>> bad_lits = {
                {{100, 5015}, {200, 300}},
                {{5013, 5020}, {10, 20}, {5000, 5006}},
                {{5010, 5005}, {5001, 5001}, {99999, 100000}},
                {{4990, 5000}, {5000, 5003}},  // touching ranges merging across cut 5000
            };
            for (size_t k = 0; k < bad_lits.size(); ++k) {
                const auto ref = tok.encode(t, tqllm::Tokenizer::Specials::all, nullptr, &bad_lits[k]);
                const auto got1 = tqserve::encode_prompt_cached(tok, t, &bad_lits[k]);
                const auto got2 = tqserve::encode_prompt_cached(tok, t + "[INST]a", &bad_lits[k]);
                const auto ref2 = tok.encode(t + "[INST]a", tqllm::Tokenizer::Specials::all, nullptr, &bad_lits[k]);
                check(got1 == ref && got2 == ref2,
                      "unnormalized literal_ranges case " + std::to_string(k) + " matches real Tokenizer bit-exactly");
            }
        }

        // 5c. Same-address Tokenizer reload with UNCHANGED cut-tag IDs ([INST]==2) but swapped ordinary IDs ('a'<->'b').
        {
            auto write_ab = [&](const std::filesystem::path & path, bool swap_ab) {
                GgufWriter w;
                w.kv_str("general.architecture", "qwen2");
                w.kv_str("tokenizer.ggml.model", "gpt2");
                w.kv_str("tokenizer.ggml.pre", "qwen2");
                w.kv_strs("tokenizer.ggml.tokens", swap_ab ? std::vector<std::string>{"b", "a", "[INST]"}
                                                           : std::vector<std::string>{"a", "b", "[INST]"});
                w.kv_i32s("tokenizer.ggml.token_type", {1, 1, 3});
                w.kv_strs("tokenizer.ggml.merges", {});
                w.kv_u32("tokenizer.ggml.eos_token_id", 2);
                w.write(path);
            };
            const auto p1 = dir / "ab1.gguf";
            const auto p2 = dir / "ab2.gguf";
            write_ab(p1, false);
            write_ab(p2, true);
            tqllm::Tokenizer tok;
            tok.load(p1.string());
            const uint64_t g1 = tok.generation();
            const std::string t = std::string(5000, 'a') + "[INST]b";
            const auto c1 = tqserve::encode_prompt_cached(tok, t, nullptr);
            check(c1 == tok.encode(t), "reload same tag_ids: model 1 exact");
            tok.load(p2.string());
            check(tok.generation() != g1, "reload bumps Tokenizer::generation()");
            const auto ref2 = tok.encode(t);
            const auto c2 = tqserve::encode_prompt_cached(tok, t, nullptr);
            check(c2 == ref2 && c2 != c1, "reload same tag_ids: model 2 never reuses stale model 1 ordinary IDs");
        }

        // 5d. Nanbeige SPM (spm_=true): plain text at from==0 (at_start==true), merges, literal_ranges, and multi-turn cut.
        {
            GgufWriter ws;
            ws.kv_str("general.architecture", "nanbeige");
            ws.kv_str("tokenizer.ggml.model", "gpt2");
            ws.kv_str("tokenizer.ggml.pre", "nanbeige");
            ws.kv_strs("tokenizer.ggml.tokens",
                       {"\xe2\x96\x81", "a", "b", "c", "\xe2\x96\x81" "a", "ab", "<|im_start|>", "<|im_end|>",
                        "<", "|", "i", "m", "_", "s", "t", "r", ">"});
            ws.kv_i32s("tokenizer.ggml.token_type", {1, 1, 1, 1, 1, 1, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1});
            ws.kv_strs("tokenizer.ggml.merges", {"\xe2\x96\x81 a", "a b"});
            ws.kv_u32("tokenizer.ggml.eos_token_id", 7);
            const auto p = dir / "spm.gguf";
            ws.write(p);
            tqllm::Tokenizer tok;
            tok.load(p.string());
            std::string t1 = "ab" + std::string(5000, 'b') + "<|im_end|><|im_start|>";
            const size_t lb = t1.size();
            t1 += "<|im_start|>ab";
            const size_t le = t1.size();
            t1 += "<|im_end|><|im_start|>c";
            const std::vector<std::pair<size_t, size_t>> lr1 = {{lb, le}};
            const std::string t2 = t1 + " ab<|im_end|><|im_start|>a";
            const auto r1 = tok.encode(t1, tqllm::Tokenizer::Specials::all, nullptr, &lr1);
            const auto r2 = tok.encode(t2, tqllm::Tokenizer::Specials::all, nullptr, &lr1);
            const auto c1 = tqserve::encode_prompt_cached(tok, t1, &lr1);
            const auto c2 = tqserve::encode_prompt_cached(tok, t2, &lr1);
            check(c1 == r1 && c2 == r2, "real Tokenizer (Nanbeige SPM from==0 + merges + lits): cached turns 1 & 2 exact");
        }

        // 5e. Mistral/NemoChonk Tekken (merges, boundary-touching literal_ranges, new suffix literal_ranges) + Gemma 4 spm_bpe.
        {
            GgufWriter wt;
            wt.kv_str("general.architecture", "nemochonk");
            wt.kv_str("tokenizer.ggml.model", "gpt2");
            wt.kv_str("tokenizer.ggml.pre", "tekken-num3");
            wt.kv_strs("tokenizer.ggml.tokens",
                       {"<s>", "</s>", "[INST]", "[/INST]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]",
                        "a", "b", "ab", "1", "2", "3", " ", "[", "]", "I", "N", "S", "T", "\xc4\xa0"});
            wt.kv_i32s("tokenizer.ggml.token_type",
                       {3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1});
            wt.kv_strs("tokenizer.ggml.merges", {"a b"});
            wt.kv_u32("tokenizer.ggml.eos_token_id", 1);
            const auto p = dir / "tekken.gguf";
            wt.write(p);
            tqllm::Tokenizer tok;
            tok.load(p.string());
            std::string t1 = "<s>[INST]" + std::string(5000, 'a') + "ab123[/INST]b</s>[TOOL_RESULTS]";
            const size_t lb1 = t1.size();
            t1 += "[INST]ab";
            const size_t le1 = t1.size();  // touches cut [/TOOL_RESULTS] on the left!
            t1 += "[/TOOL_RESULTS]";
            const std::vector<std::pair<size_t, size_t>> lr1 = {{lb1, le1}};
            std::string t2 = t1 + "ab123</s>[INST]";
            const size_t lb2 = t2.size();  // new suffix literal range
            t2 += "[INST]ba";
            const size_t le2 = t2.size();
            t2 += "[/INST]";
            const std::vector<std::pair<size_t, size_t>> lr2 = {lr1[0], {lb2, le2}};
            const auto r1 = tok.encode(t1, tqllm::Tokenizer::Specials::all, nullptr, &lr1);
            const auto r2 = tok.encode(t2, tqllm::Tokenizer::Specials::all, nullptr, &lr2);
            const auto c1 = tqserve::encode_prompt_cached(tok, t1, &lr1);
            const auto c2 = tqserve::encode_prompt_cached(tok, t2, &lr2);
            check(c1 == r1 && c2 == r2, "real Tokenizer (Tekken merges + boundary/suffix lits): cached turns 1 & 2 exact");

            // Concurrent multi-threaded encode_prompt_cached stress test on immutable loaded Tokenizer.
            std::atomic<int> thread_bad{0};
            std::vector<std::thread> threads;
            for (int tid = 0; tid < 4; ++tid) {
                threads.emplace_back([&, tid]() {
                    for (int it = 0; it < 20; ++it) {
                        const std::string tp = t2 + "ab</s>[INST]" + std::string(size_t(tid + 1), 'a') + "[/INST]";
                        const auto want = tok.encode(tp, tqllm::Tokenizer::Specials::all, nullptr, &lr2);
                        const auto got = tqserve::encode_prompt_cached(tok, tp, &lr2);
                        if (got != want) thread_bad.fetch_add(1, std::memory_order_relaxed);
                    }
                });
            }
            for (auto & th : threads) th.join();
            check(thread_bad.load() == 0, "concurrent multi-threaded encode_prompt_cached matches uncached");
        }

        // 5f. Gemma 4 (spm_bpe_=true): cached multi-turn parity across <|turn> boundaries.
        {
            GgufWriter wg;
            wg.kv_str("general.architecture", "gemma4");
            wg.kv_str("tokenizer.ggml.model", "gemma4");
            wg.kv_strs("tokenizer.ggml.tokens", {"\xe2\x96\x81", "\n", "a", "b", "u", "s", "e", "r", "m", "o", "d", "l",
                                                 "<|turn>", "<turn|>"});
            wg.kv_i32s("tokenizer.ggml.token_type", {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3});
            wg.kv_strs("tokenizer.ggml.merges", {});
            wg.kv_u32("tokenizer.ggml.eos_token_id", 13);
            const auto p = dir / "gemma4.gguf";
            wg.write(p);
            tqllm::Tokenizer tok;
            tok.load(p.string());
            const std::string g1 = "<|turn>user\n" + std::string(5000, 'a') + " b<turn|>\n<|turn>model\n";
            const std::string g2 = g1 + "ab<turn|>\n<|turn>user\nba<turn|>\n<|turn>model\n";
            check(tqserve::encode_prompt_cached(tok, g1, nullptr) == tok.encode(g1) &&
                  tqserve::encode_prompt_cached(tok, g2, nullptr) == tok.encode(g2),
                  "real Tokenizer (Gemma 4 spm_bpe): cached turns 1 & 2 exact");
        }
    }

    // 6. find_turn_opener_before: header validation, literal-range skipping (including unnormalized), and negative cases.
    {
        const std::string mix = "<|user|>literal <|turn>user\n text<|user|>probe";
        const std::vector<std::pair<size_t, size_t>> mix_lit = {{8, 33}};
        check(tqserve::find_turn_opener_before(mix, mix.size() - 5, &mix_lit) == 33u,
              "find_turn_opener_before: picks valid immediate <|user|> header");

        const std::string muse = "prev<|eot|><|start|>user<|message|>probe";
        check(tqserve::find_turn_opener_before(muse, muse.size() - 5, nullptr) == 11u,
              "find_turn_opener_before: recognizes Muse <|start|>user<|message|> header");

        const std::string gemma = "prev<turn|>\n<|turn>user\nprobe";
        check(tqserve::find_turn_opener_before(gemma, gemma.size() - 5, nullptr) == 12u,
              "find_turn_opener_before: recognizes Gemma <|turn>user\\n header");

        // Assistant text mentioning [INST] followed by a custom template header must return npos (not mid-reply!).
        const std::string custom = "Assistant: Explain [INST] syntax\nUser: probe";
        check(tqserve::find_turn_opener_before(custom, custom.size() - 5, nullptr) == std::string::npos,
              "find_turn_opener_before: rejects [INST] inside assistant reply on custom template");

        // Opener inside an unnormalized (unsorted/overlapping) literal range must be rejected.
        const std::string lit_op = "prev[INST]probe";
        const std::vector<std::pair<size_t, size_t>> unnorm_lit = {{100, 200}, {0, 12}, {5, 8}};
        check(tqserve::find_turn_opener_before(lit_op, lit_op.size() - 5, &unnorm_lit) == std::string::npos,
              "find_turn_opener_before: skips opener inside unnormalized overlapping literal range");

        check(tqserve::find_turn_opener_before(muse, 0, nullptr) == std::string::npos,
              "find_turn_opener_before: at==0 returns npos");
    }

    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "prompt cache encode: OK\n";
    return 0;
}
