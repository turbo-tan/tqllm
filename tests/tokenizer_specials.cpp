// Tokenizer::encode(text, Specials::user_only, offsets): control tokens written in the text are tokenized as text, the
// user-defined ones still match atomically (HF split_special_tokens=True, how pplx-embed-v2-context builds its document
// input: "[D] " is split, "<|chunk_sep|>" is one token), and every id comes with the byte range of the text it covers.
#include "tqllm/tokenizer.hpp"
#include "chat_renderer.hpp"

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

    // Overlapping special tokens: longest-match tie-breaking must match across encode(text), offsets, and literal_ranges.
    {
        GgufWriter wo;
        wo.kv_str("general.architecture", "qwen2");
        wo.kv_str("tokenizer.ggml.model", "gpt2");
        wo.kv_str("tokenizer.ggml.pre", "qwen2");
        //            0    1    2    3    4    5        6            7
        wo.kv_strs("tokenizer.ggml.tokens", {"a", "b", "<", "|", ">", "<|x|>", "<|x|>extra", "!"});
        wo.kv_i32s("tokenizer.ggml.token_type", {1, 1, 1, 1, 1, 3, 3, 1});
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
        check(ids_plain == exp && ids_off == exp && ids_lit == exp,
              "overlapping specials: longest-match tie-breaking consistent across plain/offsets/literal_ranges");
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
    std::remove(path.c_str()); rmdir(dir.c_str());
    std::cout << (failures ? "tokenizer specials: FAILED\n" : "tokenizer specials: OK\n");
    return failures ? 1 : 0;
}
