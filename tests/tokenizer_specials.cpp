// Tokenizer::encode(text, Specials::user_only, offsets): control tokens written in the text are tokenized as text, the
// user-defined ones still match atomically (HF split_special_tokens=True, how pplx-embed-v2-context builds its document
// input: "[D] " is split, "<|chunk_sep|>" is one token), and every id comes with the byte range of the text it covers.
#include "tqllm/tokenizer.hpp"
#include "chat_renderer.hpp"
#include "session.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const std::string & what) {
    if (!ok) { std::cerr << "FAIL: " << what << "\n"; ++failures; }
}
struct GgufWriter {
    std::string body; uint64_t n = 0;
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
    void write(const std::string & path) const {
        std::string h = "GGUF"; put<uint32_t>(h, 3); put<uint64_t>(h, 0); put<uint64_t>(h, n);
        std::ofstream(path, std::ios::binary) << h << body;
    }
};
std::string join(const std::vector<uint32_t> & v) { std::string s; for (auto x : v) s += std::to_string(x) + " "; return s; }
}  // namespace

int main() {
    char tmpl[] = "/tmp/tqllm-tokspec-XXXXXX";
    const std::string dir = mkdtemp(tmpl);
    GgufWriter w;
    w.kv_str("general.architecture", "qwen35");
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str("tokenizer.ggml.pre", "qwen35");
    //            0    1    2    3    4    5    6         7          8       9       10   11   12   13   14    15    16    17
    w.kv_strs("tokenizer.ggml.tokens", {"a", "b", "[", "]", "D", "\xc4\xa0", "<|sep|>", "[D] ", "\xc4\xa0" "a", "<", "|", "s", "e", "p", ">", "<think>", "t", "h"});
    w.kv_i32s("tokenizer.ggml.token_type", {1, 1, 1, 1, 1, 1, 4, 3, 1, 1, 1, 1, 1, 1, 1, 3, 1, 1});
    w.kv_strs("tokenizer.ggml.merges", {"\xc4\xa0 a"});
    w.kv_u32("tokenizer.ggml.eos_token_id", 6);
    const std::string path = dir + "/mock.gguf";
    w.write(path);
    tqllm::Tokenizer t;
    t.load(path);
    const std::string text = "[D] a<|sep|>b a";   // "[D] " is a control token, "<|sep|>" user-defined
    check(join(t.encode(text)) == "7 0 6 1 8 ", "encode(): every added token matched: " + join(t.encode(text)));
    std::vector<std::pair<uint32_t, uint32_t>> off;
    const auto ids = t.encode(text, tqllm::Tokenizer::Specials::user_only, &off);
    check(join(ids) == "2 4 3 8 6 1 8 ", "user_only: the control token is text, the user-defined one matches: " + join(ids));
    const std::vector<std::pair<uint32_t, uint32_t>> want = {{0, 1}, {1, 2}, {2, 3}, {3, 5}, {5, 12}, {12, 13}, {13, 15}};
    check(off == want, "user_only: byte ranges per id");
    // Specials::all with offsets runs the offsets implementation (without offsets it is encode() itself)
    std::vector<std::pair<uint32_t, uint32_t>> off_all;
    const auto all_ids = t.encode(text, tqllm::Tokenizer::Specials::all, &off_all);
    check(join(all_ids) == "7 0 6 1 8 ", "Specials::all with offsets: both added tokens matched: " + join(all_ids));
    const std::vector<std::pair<uint32_t, uint32_t>> want_all = {{0, 4}, {4, 5}, {5, 12}, {12, 13}, {13, 15}};
    check(off_all == want_all, "Specials::all: byte ranges per id");

    // Specials::none suppresses both control and user-defined specials.
    std::vector<std::pair<uint32_t, uint32_t>> off_none;
    const auto none_ids = t.encode(text, tqllm::Tokenizer::Specials::none, &off_none);
    check(join(none_ids) == "2 4 3 8 9 10 11 12 13 10 14 1 8 ", "Specials::none: no special token matched: " + join(none_ids));
    check(off_none.size() == none_ids.size() && off_none.front().first == 0 && off_none.back().second == text.size(),
          "Specials::none: byte offsets cover full text");

    // literal_ranges: specials outside literal ranges stay atomic; specials inside or straddling literal ranges
    // tokenize as plain text while keeping BPE merges contiguous across boundaries.
    {
        const std::string prompt = "[D] a<|sep|>b a<|sep|>";
        // Mark the middle "<|sep|>b" (bytes 5..13) as literal, plus test unsorted/overlapping/OOB range normalization.
        const std::vector<std::pair<size_t, size_t>> lit = {{10, 13}, {5, 12}, {999, 1000}};
        std::vector<std::pair<uint32_t, uint32_t>> off_lit;
        const auto lit_ids = t.encode(prompt, tqllm::Tokenizer::Specials::all, &off_lit, &lit);
        check(join(lit_ids) == "7 0 9 10 11 12 13 10 14 1 8 6 ",
              "literal_ranges: first [D] and trailing <|sep|> stay special, middle <|sep|> is literal: " + join(lit_ids));
        check(off_lit.size() == lit_ids.size() && off_lit.front() == std::make_pair(0u, 4u) &&
              off_lit.back() == std::make_pair(uint32_t(prompt.size() - 7), uint32_t(prompt.size())),
              "literal_ranges: byte offsets align with real and literal tokens");
        // Straddling boundary (only the last byte of "<|sep|>" is inside the literal range): must still reject special!
        const std::vector<std::pair<size_t, size_t>> straddle = {{11, 13}};
        const auto straddle_ids = t.encode(prompt, tqllm::Tokenizer::Specials::all, nullptr, &straddle);
        check(straddle_ids == lit_ids, "literal_ranges: special straddling a literal boundary is tokenized literally");
        // Contiguous BPE merge across literal boundary: space outside literal + 'a' inside literal still merges to "\xc4\xa0a" (8).
        const std::string bpe_text = " a";
        const std::vector<std::pair<size_t, size_t>> lit_a = {{1, 2}};
        check(t.encode(bpe_text, tqllm::Tokenizer::Specials::all, nullptr, &lit_a) == std::vector<uint32_t>{8},
              "literal_ranges: preserves contiguous BPE merge across literal boundary");

        // Non-literal interval search skipping: many preceding control tokens + large trailing literal payload
        // containing absent/present special spellings must stay linear and exact.
        std::string big;
        constexpr int kCtrl = 200;
        for (int i = 0; i < kCtrl; ++i) big += "[D] ";
        const size_t lit_beg = big.size();
        for (int i = 0; i < 4096; ++i) big += "a<|sep|>b";
        const size_t lit_end = big.size();
        big += "<|sep|>";
        const std::vector<std::pair<size_t, size_t>> big_lit = {{lit_beg, lit_end}};
        const auto big_ids = t.encode(big, tqllm::Tokenizer::Specials::all, nullptr, &big_lit);
        const size_t n_sep = size_t(std::count(big_ids.begin(), big_ids.end(), 6u));
        const size_t n_ctrl = size_t(std::count(big_ids.begin(), big_ids.end(), 7u));
        check(n_ctrl == size_t(kCtrl) && n_sep == 1u && big_ids.back() == 6u,
              "literal_ranges: skips large literal payload during special scan while keeping surrounding specials");
    }

    // Nanbeige SPM (metaspace prepend_scheme=first): literal_ranges must not restart metaspace mid-prompt.
    {
        GgufWriter ws;
        ws.kv_str("general.architecture", "nanbeige");
        ws.kv_str("tokenizer.ggml.model", "gpt2");
        ws.kv_str("tokenizer.ggml.pre", "nanbeige");
        //            0                 1    2    3    4    5    6    7    8         9
        ws.kv_strs("tokenizer.ggml.tokens", {"\xe2\x96\x81", "a", "b", "<", "|", "s", "e", "p", ">", "<|sep|>"});
        ws.kv_i32s("tokenizer.ggml.token_type", {1, 1, 1, 1, 1, 1, 1, 1, 1, 3});
        ws.kv_strs("tokenizer.ggml.merges", {});
        ws.kv_u32("tokenizer.ggml.eos_token_id", 9);
        const std::string spm_path = dir + "/mock_spm.gguf";
        ws.write(spm_path);
        tqllm::Tokenizer ts;
        ts.load(spm_path);
        const std::string spm_prompt = "<|sep|>a<|sep|>b<|sep|>";
        const std::vector<std::pair<size_t, size_t>> spm_lit = {{7, 16}};
        const auto spm_ids = ts.encode(spm_prompt, tqllm::Tokenizer::Specials::all, nullptr, &spm_lit);
        // Expected: [9 (<|sep|>), 1 (a), 3 (<), 4 (|), 5 (s), 6 (e), 7 (p), 4 (|), 8 (>), 2 (b), 9 (<|sep|>)] - NO 0 (metaspace)!
        check(join(spm_ids) == "9 1 3 4 5 6 7 4 8 2 9 ",
              "literal_ranges (Nanbeige SPM): no spurious metaspace prefix inserted mid-prompt: " + join(spm_ids));
        std::remove(spm_path.c_str());
    }

    // Overlapping special tokens + single-byte special + literal boundary clipping + user_only overlap + reload.
    {
        GgufWriter wo;
        wo.kv_str("general.architecture", "qwen2");
        wo.kv_str("tokenizer.ggml.model", "gpt2");
        wo.kv_str("tokenizer.ggml.pre", "qwen2");
        //                                    0    1    2    3    4    5        6            7    8    9    10   11   12   13   14   15
        wo.kv_strs("tokenizer.ggml.tokens", {"a", "b", "<", "|", ">", "<|x|>", "<|x|>extra", "!", "x", "e", "t", "r", "2", "<|x|>extra2", "!", "y"});
        // 5 (<|x|>) is user-defined (4); 6 (<|x|>extra) and 13 (<|x|>extra2) are control (3); 7 (!) is single-byte control (3)
        // Note: 14 ("!") duplicates 7 as normal piece so special_to_id_ keeps 7 and Specials::none encodes "!" via 14.
        wo.kv_i32s("tokenizer.ggml.token_type", {1, 1, 1, 1, 1, 4, 3, 3, 1, 1, 1, 1, 1, 3, 1, 1});
        wo.kv_strs("tokenizer.ggml.merges", {});
        wo.kv_u32("tokenizer.ggml.eos_token_id", 5);
        const std::string ov_path = dir + "/mock_overlap.gguf";
        wo.write(ov_path);
        tqllm::Tokenizer to;
        to.load(ov_path);
        const std::string ov_text = "a<|x|>extra!b";
        const auto ids_plain = to.encode(ov_text);
        std::vector<std::pair<uint32_t, uint32_t>> ov_off;
        const auto ids_off = to.encode(ov_text, tqllm::Tokenizer::Specials::all, &ov_off);
        const std::vector<std::pair<size_t, size_t>> unrel_lit = {{ov_text.size() - 1, ov_text.size()}};
        const auto ids_lit = to.encode(ov_text, tqllm::Tokenizer::Specials::all, nullptr, &unrel_lit);
        const std::vector<uint32_t> exp = {0u, 6u, 7u, 1u};
        const std::vector<std::pair<uint32_t, uint32_t>> exp_off = {{0, 1}, {1, 11}, {11, 12}, {12, 13}};
        check(ids_plain == exp && ids_off == exp && ids_lit == exp && ov_off == exp_off,
              "overlapping specials + single-byte special: consistent across plain/offsets/literal_ranges");

        // Single-byte special at start, end, and inside literal_ranges.
        check(to.encode("!a!") == std::vector<uint32_t>{7u, 0u, 7u},
              "single-byte special: matches at start and end of string");
        const std::vector<std::pair<size_t, size_t>> lit_bang = {{0, 1}};
        check(to.encode("!a!", tqllm::Tokenizer::Specials::all, nullptr, &lit_bang) == std::vector<uint32_t>{14u, 0u, 7u},
              "single-byte special: suppressed inside literal_ranges, matched outside");

        // Literal range clipping a longer special ("<|x|>extra2" at [1, 12)) falls back to the shorter prefix "<|x|>" ([1, 6))!
        const std::string ov2 = "a<|x|>extra2";
        const std::vector<std::pair<size_t, size_t>> clip_extra = {{7, 12}};
        const auto ids_clip = to.encode(ov2, tqllm::Tokenizer::Specials::all, nullptr, &clip_extra);
        check(ids_clip == std::vector<uint32_t>{0u, 5u, 9u, 8u, 10u, 11u, 0u, 12u},
              "overlapping specials: literal range clipping longer match falls back to shorter prefix");

        // Specials::user_only matches user-defined "<|x|>" (5) even when control "<|x|>extra" (6) would win under ::all.
        const auto ids_uo = to.encode(ov_text, tqllm::Tokenizer::Specials::user_only);
        check(ids_uo == std::vector<uint32_t>{0u, 5u, 9u, 8u, 10u, 11u, 0u, 14u, 1u},
              "Specials::user_only: matches user-defined prefix instead of longer control special");

        // Copy and move semantics preserve SpecialTrie matching.
        const tqllm::Tokenizer to_copy = to;
        check(to_copy.encode(ov_text) == exp && to_copy.encode(ov_text, tqllm::Tokenizer::Specials::user_only) == ids_uo,
              "Tokenizer copy preserves SpecialTrie matching");
        tqllm::Tokenizer to_moved = std::move(to);
        check(to_moved.encode(ov_text) == exp && to_moved.encode(ov_text, tqllm::Tokenizer::Specials::user_only) == ids_uo,
              "Tokenizer move preserves SpecialTrie matching");

        // Reloading the same Tokenizer instance clears old special tries completely (both non-empty and empty specials).
        to_moved.load(path);
        check(to_moved.encode(text) == std::vector<uint32_t>{7u, 0u, 6u, 1u, 8u},
              "Tokenizer::load() reload: rebuilds special tries without stale entries");
        GgufWriter we;
        we.kv_str("general.architecture", "qwen2");
        we.kv_str("tokenizer.ggml.model", "gpt2");
        we.kv_str("tokenizer.ggml.pre", "qwen2");
        we.kv_strs("tokenizer.ggml.tokens", {"a", "b", "!"});
        we.kv_i32s("tokenizer.ggml.token_type", {1, 1, 1});
        we.kv_strs("tokenizer.ggml.merges", {});
        we.kv_u32("tokenizer.ggml.eos_token_id", 0);
        const std::string empty_sp_path = dir + "/mock_no_specials.gguf";
        we.write(empty_sp_path);
        to_moved.load(empty_sp_path);
        check(to_moved.encode("a!b") == std::vector<uint32_t>{0u, 2u, 1u},
              "Tokenizer::load() reload to empty specials clears trie cleanly");
        std::remove(empty_sp_path.c_str());
        std::remove(ov_path.c_str());
    }

    // piece(): the vocabulary text of control / user-defined tokens too (they live in the special map, not the piece table).
    // tqserve renders {{ bos_token }} with piece(bos_id); "" for a control BOS dropped BOS from every Gemma 4 chat prompt.
    check(t.piece(7) == "[D] ", "piece() of a control token: '" + t.piece(7) + "'");
    check(t.piece(6) == "<|sep|>", "piece() of a user-defined token: '" + t.piece(6) + "'");
    check(t.piece(0) == "a" && t.piece(99999999).empty(), "piece() of a normal token / an id outside the vocabulary");
    check(join(t.encode(t.piece(7) + "a")) == "7 0 ", "piece(id) encodes back to id");
    {  // the renderer tqserve / tqtop serve chat with: a control-token BOS from the GGUF reaches the encoded prompt. A
       // renderer built with "" (3.2.0) or with piece() blind to control tokens (cd7309bc9) starts with 'x' instead
        GgufWriter g;
        g.kv_str("general.architecture", "qwen35");
        g.kv_str("tokenizer.ggml.model", "gpt2");
        g.kv_str("tokenizer.ggml.pre", "qwen35");
        //                                     0    1    2        3
        g.kv_strs("tokenizer.ggml.tokens", {"x", "y", "<bos>", "<eos>"});
        g.kv_i32s("tokenizer.ggml.token_type", {1, 1, 3, 3});
        g.kv_strs("tokenizer.ggml.merges", {});
        g.kv_u32("tokenizer.ggml.bos_token_id", 2);
        g.kv_u32("tokenizer.ggml.eos_token_id", 3);
        const std::string bpath = dir + "/bos.gguf";
        g.write(bpath);
        tqllm::Tokenizer bt;
        bt.load(bpath);
        const auto render = tqserve::model_chat_renderer("{{ bos_token }}{{ messages[0]['content'] }}{{ eos_token }}", bt);
        tqllm::Json content; content.kind = tqllm::Json::String; content.str = "xy";
        tqllm::Json role; role.kind = tqllm::Json::String; role.str = "user";
        tqllm::Json m; m.kind = tqllm::Json::Object; m.obj = {{"role", role}, {"content", content}};
        tqllm::Json msgs; msgs.kind = tqllm::Json::Array; msgs.arr.push_back(m);
        tqllm::Json kw; kw.kind = tqllm::Json::Object;
        const auto ids = bt.encode(render(msgs, nullptr, kw));
        check(join(ids) == "2 0 1 3 ", "model_chat_renderer: BOS / EOS ids in the encoded chat prompt: " + join(ids));
        std::remove(bpath.c_str());
    }
    {   // Qwen4 default reasoning effort token-ID parity (#292): pre="qwen4" (ignore_merges=true) resolves
        // " high" as 1 whole-piece token without BPE merges, whereas "xhigh" splits into 2 tokens (" x" + "high", +1 token).
        GgufWriter q4;
        q4.kv_str("general.architecture", "qwen35");
        q4.kv_str("tokenizer.ggml.model", "gpt2");
        q4.kv_str("tokenizer.ggml.pre", "qwen4");
        const std::vector<std::string> q4_toks = {
            // 0..17: base GPT-2 byte pieces
            "R", "e", "a", "s", "o", "n", "i", "g", "f", "t", "h", "x", "H", ".", "u", "r", "y", "m",
            // 18..19: space (U+0120) and newline (U+010A)
            "\xc4\xa0", "\xc4\x8a",
            // 20..22: control tokens
            "<|im_start|>", "<|im_end|>", "<think>",
            // 23..65: word pieces (61="U+0120+x", 64="high", 65="U+0120+high" with no merges for " high")
            "sy", "sys", "syst", "syste", "system",
            "us", "use", "user",
            "as", "ass", "assi", "assis", "assist", "assista", "assistan", "assistant",
            "Hi", "Re", "Reas", "Reaso", "Reason", "Reasoni", "Reasonin", "Reasoning",
            "\xc4\xa0" "e", "\xc4\xa0" "ef", "\xc4\xa0" "eff", "\xc4\xa0" "effo", "\xc4\xa0" "effor", "\xc4\xa0" "effort",
            "\xc4\xa0" "i", "\xc4\xa0" "is",
            "\xc4\xa0" "s", "\xc4\xa0" "se", "\xc4\xa0" "set",
            "\xc4\xa0" "t", "\xc4\xa0" "to",
            "\xc4\xa0" "x",
            "hi", "hig", "high",
            "\xc4\xa0" "high"
        };
        std::vector<int32_t> q4_types(q4_toks.size(), 1);
        q4_types[20] = q4_types[21] = q4_types[22] = 3;
        const std::vector<std::string> q4_merges = {
            "s y", "sy s", "sys t", "syst e", "syste m",
            "u s", "us e", "use r",
            "a s", "as s", "ass i", "assi s", "assis t", "assist a", "assista n", "assistan t",
            "H i",
            "R e", "Re as", "Reas o", "Reaso n", "Reason i", "Reasoni n", "Reasonin g",
            "\xc4\xa0 e", "\xc4\xa0" "e f", "\xc4\xa0" "ef f", "\xc4\xa0" "eff o", "\xc4\xa0" "effo r", "\xc4\xa0" "effor t",
            "\xc4\xa0 i", "\xc4\xa0" "i s",
            "\xc4\xa0 s", "\xc4\xa0" "s e", "\xc4\xa0" "se t",
            "\xc4\xa0 t", "\xc4\xa0" "t o",
            "\xc4\xa0 x",
            "h i", "hi g", "hig h"
        };
        q4.kv_strs("tokenizer.ggml.tokens", q4_toks);
        q4.kv_i32s("tokenizer.ggml.token_type", q4_types);
        q4.kv_strs("tokenizer.ggml.merges", q4_merges);
        q4.kv_u32("tokenizer.ggml.eos_token_id", 21);
        const std::string q4_path = dir + "/qwen4_mock.gguf";
        q4.write(q4_path);
        tqllm::Tokenizer q4_tok;
        q4_tok.load(q4_path);

        const std::string q4_src =
            "{%- set reasoning_effort = reasoning_effort | default(none) -%}"
            "{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}"
            "{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}"
            "{%- endif -%}"
            "{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}"
            "{{- '<|im_start|>system\\nReasoning effort is set to ' + effort + '.<|im_end|>\\n' -}}"
            "{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}{%- endfor -%}"
            "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n<think>\\n' -}}{%- endif -%}";
        const auto te = tqserve::detect_template_effort(q4_src);
        const auto renderer = tqserve::model_chat_parts_renderer(q4_src, q4_tok);
        auto & so = tqserve::serve_options();
        const bool saved_hh = so.effort_has_high;
        so.effort_has_high = te.has_high;
        const auto req = tqserve::parse_request(R"({"messages":[{"role":"user","content":"Hi"}]})",
                                                512, "", true, true, te.default_effort, &renderer, nullptr);
        const auto req_xhi = tqserve::parse_request(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"xhigh"})",
                                                    512, "", true, true, te.default_effort, &renderer, nullptr);
        so.effort_has_high = saved_hh;
        check(req.ok, "qwen4 mock request parses: " + req.error);
        const auto got_ids = q4_tok.encode(req.prompt_text, tqllm::Tokenizer::Specials::all, nullptr, &req.literal_ranges);
        const auto xhi_ids = q4_tok.encode(req_xhi.prompt_text, tqllm::Tokenizer::Specials::all, nullptr, &req_xhi.literal_ranges);
        // HF reference: <|im_start|> system \n Reasoning <space>effort <space>is <space>set <space>to <space>high . <|im_end|> \n
        //               <|im_start|> user \n Hi <|im_end|> \n <|im_start|> assistant \n <think> \n
        auto id_of = [&](const std::string & s) -> uint32_t {
            for (size_t i = 0; i < q4_toks.size(); ++i)
                if (q4_toks[i] == s) return uint32_t(i);
            return ~0u;
        };
        const std::vector<uint32_t> hf_ref = {
            id_of("<|im_start|>"), id_of("system"), id_of("\xc4\x8a"),
            id_of("Reasoning"), id_of("\xc4\xa0" "effort"), id_of("\xc4\xa0" "is"),
            id_of("\xc4\xa0" "set"), id_of("\xc4\xa0" "to"), id_of("\xc4\xa0" "high"), id_of("."),
            id_of("<|im_end|>"), id_of("\xc4\x8a"),
            id_of("<|im_start|>"), id_of("user"), id_of("\xc4\x8a"),
            id_of("Hi"), id_of("<|im_end|>"), id_of("\xc4\x8a"),
            id_of("<|im_start|>"), id_of("assistant"), id_of("\xc4\x8a"),
            id_of("<think>"), id_of("\xc4\x8a")
        };
        check(got_ids == hf_ref,
              "Qwen4 plain prompt token IDs match HF reference (got " + std::to_string(got_ids.size()) +
              " tokens vs HF " + std::to_string(hf_ref.size()) + ": " + join(got_ids) + " vs " + join(hf_ref) + ")");
        check(xhi_ids.size() == hf_ref.size() + 1 && xhi_ids[8] == id_of("\xc4\xa0" "x") && xhi_ids[9] == id_of("high"),
              "Qwen4 explicit xhigh splits into ' x' + 'high' (+1 token)");
        std::remove(q4_path.c_str());
    }
    std::remove(path.c_str()); rmdir(dir.c_str());
    std::cout << (failures ? "tokenizer specials: FAILED\n" : "tokenizer specials: OK\n");
    return failures ? 1 : 0;
}
