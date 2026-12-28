// Streaming deltas: StreamWriter::update() (incremental, O(n) per stream) sends exactly the bytes update_reference()
// (finish() on the whole prefix per token, O(n^2)) sends, on fuzzed byte-level token streams fed in spec-sized steps:
// thinking on / off, tools on / off, stop strings, EOS, multi-byte UTF-8 split across tokens, tool markers. Then the
// per-token cost of a 20K-token stream vs a 2K one (linear: about flat per token).
#include "api_adapters.hpp"
#include "session.hpp"
#include "tqllm/tokenizer.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>
#include <unistd.h>

namespace {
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
std::string utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) s += char(cp);
    else if (cp < 0x800) {s += char(0xC0 | (cp >> 6)); s += char(0x80 | (cp & 63));}
    else {s += char(0xE0 | (cp >> 12)); s += char(0x80 | ((cp >> 6) & 63)); s += char(0x80 | (cp & 63));}
    return s;
}
// byte-level vocabulary: ids 0..255 are the 256 bytes (GPT-2 byte-to-unicode pieces), then specials
std::string mock(const std::string & dir) {
    std::vector<int> bs;
    for (int b = 33; b < 127; ++b) bs.push_back(b);
    for (int b = 161; b < 173; ++b) bs.push_back(b);
    for (int b = 174; b < 256; ++b) bs.push_back(b);
    std::vector<uint32_t> code(256);
    for (int b : bs) code[b] = uint32_t(b);
    int extra = 0;
    for (int b = 0; b < 256; ++b) if (std::find(bs.begin(), bs.end(), b) == bs.end()) code[b] = 256 + extra++;
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    for (int b = 0; b < 256; ++b) {tokens.push_back(utf8(code[b])); types.push_back(1);}
    tokens.push_back("<|im_end|>"); types.push_back(3);   // 256: EOS
    tokens.push_back("</think>"); types.push_back(3);     // 257
    tokens.push_back("<|user|>"); types.push_back(3);     // 258: end of turn (GLM ends a turn with it, not with EOS)
    tokens.push_back("<think>"); types.push_back(3);      // 259: reply opens a thinking message
    GgufWriter w;
    w.kv_str("general.architecture", "qwen35");
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str("tokenizer.ggml.pre", "qwen35");
    w.kv_strs("tokenizer.ggml.tokens", tokens);
    w.kv_i32s("tokenizer.ggml.token_type", types);
    w.kv_strs("tokenizer.ggml.merges", {});
    w.kv_u32("tokenizer.ggml.eos_token_id", 256);
    w.kv_u32("tokenizer.ggml.eot_token_id", 258);
    const auto path = dir + "/mock_stream.gguf";
    w.write(path);
    return path;
}
std::vector<uint32_t> bytes(const std::string & s) {std::vector<uint32_t> v; for (unsigned char c : s) v.push_back(c); return v;}
void append_content(std::string & content, const std::string & s, bool chat) {
    if (s.rfind("data: {", 0) != 0) return;
    const auto j = tqllm::parse_json(s.substr(6));
    const auto * ch = j.get("choices");
    if (!ch || ch->arr.empty()) return;
    const auto * d = chat ? ch->arr[0].get("delta") : &ch->arr[0];
    if (const auto * t = d ? d->get(chat ? "content" : "text") : nullptr; t && t->kind == tqllm::Json::String) content += t->str;
}
}  // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() / ("tqllm_stream_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    tqllm::Tokenizer tok;
    tok.load(mock(dir.string()));
    std::mt19937 rng(23);
    const std::vector<std::string> pieces = {"hello ", "world", "\n", "\n\n", "  ", "\t", "STOP", "ST", "OP", "<tool_call>", "<tool_", "call>",
                                             "<function=", "< calls>", "</ calls>", "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>",
                                             "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>", "</ invoke>", "</ parameter>",
                                             "x", "{\"a\": 1}", "\xc3\xa9", "\xe6\x9d\xb1", "\xf0\x9f\x98\x8a", "end", "."};
    int failures = 0, cases = 0, final_failures = 0;
    for (int trial = 0; trial < 600; ++trial) {
        tqserve::ChatRequest req;
        req.chat = trial % 5 != 0;
        req.thinking = trial % 2 == 0;
        req.tools = trial % 3 == 0;
        if (trial % 4 == 1) req.stop = {"STOP"};
        if (trial % 4 == 2) req.stop = {"\n\n", "end."};
        std::vector<uint32_t> gen;
        const int parts = 5 + int(rng() % 60);
        for (int i = 0; i < parts; ++i) {
            const uint32_t r = rng() % 100;
            if (r < 3 && req.thinking) gen.push_back(257);
            else if (r < 4 && trial % 7 == 0) gen.push_back(256);
            else for (auto b : bytes(pieces[rng() % pieces.size()])) gen.push_back(b);
        }
        std::string out_new, out_ref;
        tqserve::StreamWriter a(tok, req, "m", [&](const std::string & s) {out_new += s; return true;});
        tqserve::StreamWriter b(tok, req, "m", [&](const std::string & s) {out_ref += s; return true;});
        std::vector<uint32_t> fed;
        for (size_t at = 0; at < gen.size();) {
            const size_t step = 1 + rng() % 16;  // a spec step accepts 1..16 tokens
            for (size_t j = 0; j < step && at < gen.size(); ++j) fed.push_back(gen[at++]);
            a.update(fed); b.update_reference(fed);
        }
        // the deltas of a whole stream (update() then close()) concatenate to finish()'s non-stream answer
        std::string content;
        tqserve::StreamWriter c(tok, req, "m", [&](const std::string & s) {
            append_content(content, s, req.chat);
            return true;
        });
        std::vector<uint32_t> fed2;
        for (size_t at = 0; at < gen.size();) {
            const size_t step = 1 + rng() % 16;
            for (size_t j = 0; j < step && at < gen.size(); ++j) fed2.push_back(gen[at++]);
            c.update(fed2);
        }
        tqserve::DecodeResult fin;
        tqserve::finish(tok, req, gen, fin);
        c.close(fin);
        auto esc = [](const std::string & x) { std::string o; for (char ch : x.substr(0, 160)) { if (ch == '\n') o += "\\n"; else if (ch == '\t') o += "\\t"; else o += ch; } return o; };
        if (req.chat && content != fin.text && ++final_failures <= 12)  // completions stream the reasoning as text too
            std::printf("STREAM != NON-STREAM trial %d thinking %d tools %d stops %zu\n  stream %s\n  final  %s\n", trial, int(req.thinking),
                        int(req.tools), req.stop.size(), esc(content).c_str(), esc(fin.text).c_str());
        ++cases;
        if (out_new != out_ref) {
            if (++failures <= 3) std::printf("MISMATCH trial %d thinking %d tools %d stops %zu\n  new %s\n  ref %s\n", trial, int(req.thinking), int(req.tools),
                                             req.stop.size(), out_new.substr(0, 400).c_str(), out_ref.substr(0, 400).c_str());
        }
    }
    std::printf("STREAM_INCREMENTAL %d / %d streams byte-identical to the whole-prefix reference\n", cases - failures, cases);
    std::printf("STREAM_FINAL %d / %d streams concatenate to the non-stream answer\n", cases - final_failures, cases);
    const std::string frame = "Checking.\n< calls>" + std::string(32, ' ') + "< invoke name=\"ping\"></ invoke>";
    const std::string qwen_ls = "<function=ls>\n<parameter=dir>\na\n</parameter>\n</function>\n";
    const std::string qwen_cut = "<function=write>\n<parameter=text>\nhalf a li";
    const std::string atem_ls = "<atem:function_calls>\n<atem:invoke name=\"ls\"><atem:parameter name=\"dir\">a</atem:parameter></atem:invoke>\n";
    struct StreamCase { std::string raw, text; bool calls; std::string stop = {}; std::string call_name = "ping"; std::string reason = {}; };
    for (const StreamCase &c : {StreamCase{frame + "</ calls>", "Checking.", true},
                                StreamCase{frame, frame, false},
                                StreamCase{frame + " \t\n", frame, false},
                                StreamCase{"Checking.\n< calls>< invoke name=\"ping\">< parameter name=\"text\" string=\"true\">test",
                                           "Checking.\n< calls>< invoke name=\"ping\">< parameter name=\"text\" string=\"true\">test", false},
                                StreamCase{frame + "< invoke name=\"write\">< parameter name=\"text\"",
                                           frame + "< invoke name=\"write\">< parameter name=\"text\"", false},
                                StreamCase{"Checking.\n< calls><", "Checking.\n< calls><", false},
                                StreamCase{"Checking.\n< calls>< invoke", "Checking.\n< calls>< invoke", false},
                                StreamCase{"Checking.\n< calls>< invSTOP tail", "Checking.", false, "STOP"},
                                StreamCase{frame + "</ calls>\n< calls>\n< inv", "Checking.\n< calls>\n< inv", true, {}, "ping", "length"},
                                StreamCase{frame + "</ calls>\n< cal", "Checking.\n< cal", true, {}, "ping", "length"},
                                StreamCase{frame + "</ calls>\n< calls>\n< invSTOP", "Checking.", true, "STOP", "ping", "stop"},
                                StreamCase{"Hi. " + qwen_cut, "Hi. " + qwen_cut, false},
                                StreamCase{"Hi. " + qwen_ls + qwen_cut, "Hi.\n" + qwen_cut, true, {}, "ls", "length"},
                                StreamCase{"Hi. " + qwen_ls + "<tool_call>\n<func", "Hi.\n<tool_call>\n<func", true, {}, "ls", "length"},
                                StreamCase{"Hi. " + qwen_ls + "<function", "Hi.\n<function", true, {}, "ls", "length"},
                                StreamCase{"Hi. " + qwen_ls + "<tool_call>\n<funcSTOP", "Hi.", true, "STOP", "ls", "stop"},
                                StreamCase{"Hi. " + qwen_cut + "STOP", "Hi.", false, "STOP"},
                                StreamCase{"Hi. " + atem_ls + "<atem:invoke", "Hi.\n<atem:invoke", true, {}, "ls", "length"},
                                StreamCase{"Hi. " + atem_ls + "</atem:function_calls>\n<atem:function_calls>",
                                           "Hi.\n<atem:function_calls>", true, {}, "ls", "length"},
                                StreamCase{"Hi. " + atem_ls + "<atem:invokeSTOP", "Hi.", true, "STOP", "ls", "stop"},
                                StreamCase{"The marker < calls>", "The marker < calls>", false},
                                StreamCase{"The marker < calls> is literal.", "The marker < calls> is literal.", false},
                                StreamCase{"The marker < calls> is literal. <function=ping></function>", "The marker < calls> is literal.", true}}) {
        const auto gen = bytes(c.raw);
        tqserve::ChatRequest req;
        req.chat = req.tools = true;
        req.max_tokens = uint32_t(gen.size());
        if (!c.stop.empty()) req.stop.push_back(c.stop);
        std::string out, content;
        tqserve::StreamWriter writer(tok, req, "m", [&](const std::string & s) { out += s; append_content(content, s, true); return true; });
        writer.update(gen);
        tqserve::DecodeResult fin;
        tqserve::finish(tok, req, gen, fin);
        writer.close(fin);
        const std::string reason = !c.reason.empty() ? c.reason : c.calls ? "tool_calls" : c.stop.empty() ? "length" : "stop";
        const bool ok = out.find("\"finish_reason\":\"" + reason + "\"") != std::string::npos &&
                        (out.find("\"tool_calls\":[") != std::string::npos) == c.calls &&
                        (out.find("\"name\":\"" + c.call_name + "\"") != std::string::npos) == c.calls &&
                        content == c.text && fin.text == content;
        if (!ok) {
            std::printf("DSML/Qwen/ATEM stream for %s: got content '%s' and finish '%s' (want '%s' / '%s')\n",
                        c.raw.c_str(), content.c_str(), fin.finish_reason.c_str(), c.text.c_str(), reason.c_str());
            ++final_failures;
        }
    }
    struct StopCase {
        const char * answer, * expected;
        bool thinking = false;
        bool tools = true;
        const char * stop = "\n\n";
        bool opens_thinking = false;
    };
    for (const StopCase &c : {StopCase{"\n\n< calls> is literal.", ""},
                              StopCase{"\n\n< calls> is literal.", "", true},
                              StopCase{"  Ordinary prose.\n\nIgnore this.", "Ordinary prose."},
                              StopCase{"  Ordinary prose.", "Ordinary prose."},
                              StopCase{"Checking.\n< calls>< inv XY", "Checking.", true, true, "XY"},
                              StopCase{"OK XY", "OK", true, false, "XY"},
                              StopCase{"OK there XY", "OK there", true, true, "XY"},
                              StopCase{"OK XY", "OK ", false, false, "XY"},
                              StopCase{"OK XY", "OK", false, false, "XY", true}}) {
        auto gen = bytes(c.answer);
        if (c.thinking) gen.insert(gen.begin(), 257);
        if (c.opens_thinking) gen.insert(gen.begin(), {256, 256, 256, 259, 257});
        tqserve::ChatRequest req;
        req.chat = true;
        req.tools = c.tools;
        req.thinking = c.thinking;
        req.ignore_eos = c.opens_thinking;
        req.stop = {c.stop};
        req.max_tokens = uint32_t(gen.size());
        std::string content, reference;
        tqserve::StreamWriter writer(tok, req, "m", [&](const std::string & s) { append_content(content, s, true); return true; });
        tqserve::StreamWriter oracle(tok, req, "m", [&](const std::string & s) { append_content(reference, s, true); return true; });
        std::vector<uint32_t> fed;
        for (auto id : gen) {
            fed.push_back(id);
            writer.update(fed);
            oracle.update_reference(fed);
        }
        tqserve::DecodeResult fin;
        tqserve::finish(tok, req, gen, fin);
        writer.close(fin);
        oracle.close(fin);
        if (content != c.expected || reference != content || fin.text != content) {
            std::printf("Stop text mismatch (thinking=%d): stream '%s', reference '%s', final '%s', expected '%s'\n",
                        int(c.thinking), content.c_str(), reference.c_str(), fin.text.c_str(), c.expected);
            ++final_failures;
        }
    }
    {
        std::string content;
        auto send = [&](const std::string & s) { append_content(content, s, true); return true; };
        auto first_ids = bytes("Thinking.");
        first_ids.push_back(257);
        for (auto id : bytes("Done. </par")) first_ids.push_back(id);
        tqserve::ChatRequest phase1;
        phase1.chat = phase1.tools = phase1.thinking = true;
        phase1.max_tokens = phase1.thinking_budget = uint32_t(first_ids.size());
        phase1.continuation = 1;
        tqserve::StreamWriter w1(tok, phase1, "m", send);
        w1.update(first_ids);
        tqserve::DecodeResult first;
        tqserve::finish(tok, phase1, first_ids, first);
        w1.flush(first);

        auto phase2 = phase1;
        phase2.thinking = false;
        phase2.continuation = 2;
        const auto more_ids = bytes(" continues.");
        tqserve::StreamWriter w2(tok, phase2, "m", send);
        w2.mark_role_sent();
        w2.update(more_ids);
        tqserve::DecodeResult more;
        tqserve::finish(tok, phase2, more_ids, more);
        w2.close(more);
        if (first.finish_reason != "length" || first.text != "Done. </par" || content != first.text + more.text) {
            std::printf("Thinking budget: stream '%s' differs from finalized phases '%s%s'\n",
                        content.c_str(), first.text.c_str(), more.text.c_str());
            ++final_failures;
        }
    }
    // per-token cost: linear in the stream length
    auto per_token = [&](size_t n, bool reference) {
        tqserve::ChatRequest req; req.thinking = true; req.stop = {"STOP"};
        size_t sink = 0;
        tqserve::StreamWriter w(tok, req, "m", [&](const std::string & s) {sink += s.size(); return true;});
        std::vector<uint32_t> fed;
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < n; ++i) {
            fed.push_back(uint32_t('a' + i % 26));
            if (i % 6 == 5) {if (reference) w.update_reference(fed); else w.update(fed);}
        }
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / double(n);
    };
    const double new2k = per_token(2000, false), new20k = per_token(20000, false), ref2k = per_token(2000, true), ref8k = per_token(8000, true);
    std::printf("STREAM_COST us per token: incremental 2K %.2f, 20K %.2f | reference 2K %.2f, 8K %.2f\n", new2k, new20k, ref2k, ref8k);
    auto tool_whitespace_cost = [&](size_t n, bool thinking) {
        tqserve::ChatRequest req;
        req.chat = req.tools = true;
        req.thinking = thinking;
        req.stop = {"XY"};
        auto gen = bytes("Checking.\n<function=");
        if (thinking) gen.insert(gen.begin(), 257);
        gen.insert(gen.end(), n, ' ');
        gen.push_back('x');
        if (thinking) gen.insert(gen.end(), n, ' ');  // the stable boundary is before x while these bytes arrive
        for (auto id : bytes("></function>")) gen.push_back(id);
        req.max_tokens = uint32_t(gen.size());
        std::string content;
        tqserve::StreamWriter writer(tok, req, "m", [&](const std::string & s) { append_content(content, s, true); return true; });
        const auto start = std::chrono::steady_clock::now();
        writer.update(gen);
        const double cost = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / double(gen.size());
        tqserve::DecodeResult fin;
        tqserve::finish(tok, req, gen, fin);
        writer.close(fin);
        if (fin.text != "Checking." || content != fin.text) {
            std::printf("Tool whitespace (thinking=%d): stream does not match finalized answer\n", int(thinking));
            ++final_failures;
        }
        return cost;
    };
    bool linear = new20k < 3.0 * new2k + 1.0;
    for (bool thinking : {false, true}) {
        const double spaces2k = tool_whitespace_cost(2000, thinking), spaces40k = tool_whitespace_cost(40000, thinking);
        std::printf("STREAM_TOOL_WHITESPACE_COST us per token (thinking=%d): 2K %.2f, 40K %.2f\n", int(thinking), spaces2k, spaces40k);
        linear = linear && spaces40k < 3.0 * spaces2k + 1.0;
    }
    // end of turn: the GGUF's eot id stops generation like EOS (finish() used to print past it)
    bool eog_ok = tok.is_eog(256) && tok.is_eog(258) && !tok.is_eog('a');
    {
        tqserve::ChatRequest req; req.chat = true;
        tqserve::DecodeResult r;
        auto gen = bytes("hi"); gen.push_back(258); for (auto b : bytes("tail")) gen.push_back(b);
        tqserve::finish(tok, req, gen, r);
        eog_ok = eog_ok && r.text == "hi" && r.finish_reason == "stop";
    }
    // the plain decode path splits reasoning with the same helper as finish()
    {
        tqserve::ChatRequest req; req.chat = true; req.thinking = true;
        tqserve::DecodeResult r;
        auto out = bytes("think it over"); out.push_back(257); for (auto b : bytes("answer")) out.push_back(b);
        tqserve::split_reasoning(tok, req, out, r);
        eog_ok = eog_ok && r.reasoning == "think it over" && r.text == "answer";
    }
    std::printf("STREAM_EOG end of turn + reasoning split: %s\n", eog_ok ? "PASS" : "FAIL");
    // Muse-Glimmer-1.5 multi-channel streaming vs finish() regression checks:
    // 1) stop string inside to=user when thinking=false must not leak into streamed output.
    // 2) multiple to=self segments with leading/trailing whitespace must trim per segment like finish().
    {
        std::vector<int> bs;
        for (int b = 33; b < 127; ++b) bs.push_back(b);
        for (int b = 161; b < 173; ++b) bs.push_back(b);
        for (int b = 174; b < 256; ++b) bs.push_back(b);
        std::vector<uint32_t> code(256);
        for (int b : bs) code[b] = uint32_t(b);
        int extra = 0;
        for (int b = 0; b < 256; ++b) if (std::find(bs.begin(), bs.end(), b) == bs.end()) code[b] = 256 + extra++;
        std::vector<std::string> mtoks;
        std::vector<int32_t> mtypes;
        for (int b = 0; b < 256; ++b) {mtoks.push_back(utf8(code[b])); mtypes.push_back(1);}
        mtoks.push_back("<|end_of_text|>"); mtypes.push_back(3);  // 256: EOS
        mtoks.push_back("<|eot|>"); mtypes.push_back(3);          // 257: EOT
        mtoks.push_back("<|eom|>"); mtypes.push_back(3);          // 258: EOM
        mtoks.push_back("<|start|>"); mtypes.push_back(3);        // 259
        mtoks.push_back("<|message|>"); mtypes.push_back(3);      // 260
        GgufWriter mw;
        mw.kv_str("general.architecture", "muse-glimmer");
        mw.kv_str("tokenizer.ggml.model", "gpt2");
        mw.kv_str("tokenizer.ggml.pre", "llama4");
        mw.kv_strs("tokenizer.ggml.tokens", mtoks);
        mw.kv_i32s("tokenizer.ggml.token_type", mtypes);
        mw.kv_strs("tokenizer.ggml.merges", {});
        mw.kv_u32("tokenizer.ggml.eos_token_id", 256);
        mw.kv_u32("tokenizer.ggml.eot_token_id", 257);
        const auto mpath = dir.string() + "/mock_muse_stream.gguf";
        mw.write(mpath);
        tqllm::Tokenizer mtok;
        mtok.load(mpath);

        auto & so = tqserve::serve_options();
        const bool saved_mc = so.muse_channels;
        const std::string saved_to = so.think_open, saved_tc = so.think_close, saved_toff = so.think_off;
        so.muse_channels = true;
        so.think_open.clear();
        so.think_close.clear();
        so.think_off = " to=user<|message|>";

        auto check_muse_stream = [&](const char * label, bool thinking, const std::vector<std::string> & stops,
                                     const std::vector<uint32_t> & gen) {
            tqserve::ChatRequest req;
            req.chat = true;
            req.thinking = thinking;
            req.stop = stops;
            req.max_tokens = uint32_t(gen.size() + 16);
            tqserve::DecodeResult fin;
            tqserve::finish(mtok, req, gen, fin);
            std::string sse_reasoning, sse_content;
            tqserve::StreamWriter w(mtok, req, "muse", [&](const std::string & s) {
                if (s.rfind("data: {", 0) != 0) return true;
                const auto j = tqllm::parse_json(s.substr(6));
                const auto * ch = j.get("choices");
                if (!ch || ch->arr.empty()) return true;
                if (const auto * d = ch->arr[0].get("delta"); d && d->kind == tqllm::Json::Object) {
                    if (const auto * rc = d->get("reasoning_content"); rc && rc->kind == tqllm::Json::String) sse_reasoning += rc->str;
                    if (const auto * ct = d->get("content"); ct && ct->kind == tqllm::Json::String) sse_content += ct->str;
                }
                return true;
            });
            std::vector<uint32_t> fed;
            for (uint32_t id : gen) {
                fed.push_back(id);
                w.update(fed);
            }
            w.close(fin);
            if (sse_reasoning != fin.reasoning || sse_content != fin.text) {
                std::printf("MUSE_CHANNEL_REGRESSION [%s]: stream (reasoning='%s', text='%s') != finish (reasoning='%s', text='%s')\n",
                            label, sse_reasoning.c_str(), sse_content.c_str(), fin.reasoning.c_str(), fin.text.c_str());
                ++final_failures;
            }
        };

        // 1) Stop string in to=user when thinking=false
        {
            std::vector<uint32_t> gen = bytes("hello STOP world");
            gen.push_back(257);
            check_muse_stream("stop_in_to_user_thinking_off", false, {"STOP"}, gen);
        }
        // 2) Multi-segment to=self with whitespace around <|eom|>
        {
            std::vector<uint32_t> gen;
            for (auto b : bytes("to=self")) gen.push_back(b);
            gen.push_back(260);
            for (auto b : bytes("alpha   ")) gen.push_back(b);
            gen.push_back(258); gen.push_back(259);
            for (auto b : bytes("assistant to=self")) gen.push_back(b);
            gen.push_back(260);
            for (auto b : bytes("   beta")) gen.push_back(b);
            gen.push_back(258); gen.push_back(259);
            for (auto b : bytes("assistant to=user")) gen.push_back(b);
            gen.push_back(260);
            for (auto b : bytes("ok")) gen.push_back(b);
            gen.push_back(257);
            check_muse_stream("multi_to_self_whitespace", true, {}, gen);
        }

        // 3) thinking=false, tools=true with think_off_without_tools: prompt ends before <|message|>,
        //    so StreamWriter starts in header mode and must not leak channel headers or to=self into content.
        {
            const bool saved_towt = so.think_off_without_tools;
            so.think_off_without_tools = true;
            auto check_tools_stream = [&](const char * label, const std::vector<uint32_t> & gen,
                                          const std::string & exp_r, const std::string & exp_c,
                                          size_t exp_calls) {
                tqserve::ChatRequest req;
                req.chat = true;
                req.thinking = false;
                req.tools = true;
                req.prompt_text = "<|start|>assistant";
                req.max_tokens = uint32_t(gen.size() + 16);
                tqserve::DecodeResult fin;
                tqserve::finish(mtok, req, gen, fin);
                std::string sse_reasoning, sse_content;
                tqserve::StreamWriter w(mtok, req, "muse", [&](const std::string & s) {
                    if (s.rfind("data: {", 0) != 0) return true;
                    const auto j = tqllm::parse_json(s.substr(6));
                    const auto * ch = j.get("choices");
                    if (!ch || ch->arr.empty()) return true;
                    if (const auto * d = ch->arr[0].get("delta"); d && d->kind == tqllm::Json::Object) {
                        if (const auto * rc = d->get("reasoning_content"); rc && rc->kind == tqllm::Json::String) sse_reasoning += rc->str;
                        if (const auto * ct = d->get("content"); ct && ct->kind == tqllm::Json::String) sse_content += ct->str;
                    }
                    return true;
                });
                std::vector<uint32_t> fed;
                for (uint32_t id : gen) {
                    fed.push_back(id);
                    w.update(fed);
                }
                w.close(fin);
                if (sse_reasoning != exp_r || sse_content != exp_c || fin.tool_calls.size() != exp_calls) {
                    std::printf("MUSE_TOOLS_STREAM_REGRESSION [%s]: stream (r='%s', c='%s') != exp (r='%s', c='%s', calls=%zu/%zu)\n",
                                label, sse_reasoning.c_str(), sse_content.c_str(), exp_r.c_str(), exp_c.c_str(),
                                fin.tool_calls.size(), exp_calls);
                    ++final_failures;
                }
            };
            {
                std::vector<uint32_t> gen;
                for (auto b : bytes(" to=self")) gen.push_back(b);
                gen.push_back(260);
                for (auto b : bytes("plan")) gen.push_back(b);
                gen.push_back(258); gen.push_back(259);
                for (auto b : bytes("assistant to=read_file")) gen.push_back(b);
                gen.push_back(260);
                for (auto b : bytes("<atem:function_calls><atem:invoke name=\"read_file\"><atem:parameter name=\"path\">a.txt</atem:parameter></atem:invoke></atem:function_calls>")) gen.push_back(b);
                gen.push_back(257);
                check_tools_stream("tools_self_then_atem", gen, "plan", "", 1);
            }
            {
                std::vector<uint32_t> gen;
                for (auto b : bytes(" to=user")) gen.push_back(b);
                gen.push_back(260);
                for (auto b : bytes("answer")) gen.push_back(b);
                gen.push_back(257);
                check_tools_stream("tools_direct_user", gen, "", "answer", 0);
            }
            so.think_off_without_tools = saved_towt;
        }
        // 4) /v1/completions (req.chat = false) with raw prompt text must emit incremental deltas before close().
        {
            tqserve::ChatRequest req;
            req.chat = false;
            req.thinking = false;
            req.tools = false;
            req.prompt_text = "def f():";
            const std::vector<uint32_t> gen = bytes(" return 1");
            req.max_tokens = uint32_t(gen.size() + 16);
            tqserve::DecodeResult fin;
            tqserve::finish(mtok, req, gen, fin);
            std::string streamed_before_close;
            size_t mid_chunks = 0;
            tqserve::StreamWriter w(mtok, req, "muse", [&](const std::string & s) {
                if (s.rfind("data: {", 0) != 0) return true;
                const auto j = tqllm::parse_json(s.substr(6));
                const auto * ch = j.get("choices");
                if (!ch || ch->arr.empty()) return true;
                if (const auto * tx = ch->arr[0].get("text"); tx && tx->kind == tqllm::Json::String && !tx->str.empty()) {
                    streamed_before_close += tx->str;
                    ++mid_chunks;
                }
                return true;
            });
            std::vector<uint32_t> fed;
            for (uint32_t id : gen) {
                fed.push_back(id);
                w.update(fed);
            }
            const bool emitted_incrementally = (mid_chunks > 0 && !streamed_before_close.empty());
            w.close(fin);
            if (!emitted_incrementally || streamed_before_close != fin.text) {
                std::printf("MUSE_COMPLETIONS_STREAM_REGRESSION: mid_chunks=%zu streamed='%s' fin='%s'\n",
                            mid_chunks, streamed_before_close.c_str(), fin.text.c_str());
                ++final_failures;
            }
        }

        so.muse_channels = saved_mc;
        so.think_open = saved_to;
        so.think_close = saved_tc;
        so.think_off = saved_toff;
    }
    // Inkling-2 SSE + /v1/responses streaming regressions (#648 review):
    // 1) Genuine <|content_thinking|> cut at max_tokens containing {"name": stays in reasoning_content only (no content leak/duplication).
    // 2) Direct tool call with req.thinking=true cut before <|end_message|> streams once as content only (zero reasoning_content).
    // 3) Completed call followed by cut partial opener write{"name preserves tail and keeps length.
    {
        std::vector<int> bs;
        for (int b = 33; b < 127; ++b) bs.push_back(b);
        for (int b = 161; b < 173; ++b) bs.push_back(b);
        for (int b = 174; b < 256; ++b) bs.push_back(b);
        std::vector<uint32_t> code(256);
        for (int b : bs) code[b] = uint32_t(b);
        int extra = 0;
        for (int b = 0; b < 256; ++b) if (std::find(bs.begin(), bs.end(), b) == bs.end()) code[b] = 256 + extra++;
        std::vector<std::string> itoks;
        std::vector<int32_t> itypes;
        for (int b = 0; b < 256; ++b) { itoks.push_back(utf8(code[b])); itypes.push_back(1); }
        // 256: EOS, 257: message_model, 258: content_thinking, 259: end_message, 260: content_text, 261: content_invoke_tool_json
        for (const char * t : {"<|content_model_end_sampling|>", "<|message_model|>", "<|content_thinking|>",
                               "<|end_message|>", "<|content_text|>", "<|content_invoke_tool_json|>"}) {
            itoks.push_back(t);
            itypes.push_back(3);
        }
        GgufWriter iw;
        iw.kv_str("general.architecture", "qwen35");
        iw.kv_str("tokenizer.ggml.model", "gpt2");
        iw.kv_str("tokenizer.ggml.pre", "qwen35");
        iw.kv_strs("tokenizer.ggml.tokens", itoks);
        iw.kv_i32s("tokenizer.ggml.token_type", itypes);
        iw.kv_strs("tokenizer.ggml.merges", {});
        iw.kv_u32("tokenizer.ggml.eos_token_id", 256);
        const auto ipath = dir.string() + "/mock_inkling_stream.gguf";
        iw.write(ipath);
        tqllm::Tokenizer itok;
        itok.load(ipath);

        auto & so = tqserve::serve_options();
        const auto saved_so = so;
        so.keep_high = true;
        so.think_open = "<|content_thinking|>";
        so.think_close = "<|end_message|>";
        so.think_off.clear();

        auto run_inkling_sse = [&](const char * label, const std::vector<uint32_t> & gen,
                                   const std::string & exp_r, const std::string & exp_c,
                                   size_t exp_calls, const char * exp_reason) {
            tqserve::ChatRequest req;
            req.chat = true;
            req.thinking = true;
            req.tools = true;
            req.max_tokens = uint32_t(gen.size());
            tqserve::DecodeResult fin;
            tqserve::finish(itok, req, gen, fin);
            std::string sse_r, sse_c, sse_raw, ref_raw, resp_sse;
            tqserve::ResponsesSse resp("inkling", [&](const std::string & e) { resp_sse += e; return true; });
            resp.begin();
            tqserve::StreamWriter w(itok, req, "inkling", [&](const std::string & s) {
                sse_raw += s;
                resp.feed(s);
                if (s.rfind("data: {", 0) != 0) return true;
                const auto j = tqllm::parse_json(s.substr(6));
                const auto * ch = j.get("choices");
                if (!ch || ch->arr.empty()) return true;
                if (const auto * d = ch->arr[0].get("delta"); d && d->kind == tqllm::Json::Object) {
                    if (const auto * rc = d->get("reasoning_content"); rc && rc->kind == tqllm::Json::String) sse_r += rc->str;
                    if (const auto * ct = d->get("content"); ct && ct->kind == tqllm::Json::String) sse_c += ct->str;
                }
                return true;
            });
            tqserve::StreamWriter wref(itok, req, "inkling", [&](const std::string & s) { ref_raw += s; return true; });
            std::vector<uint32_t> fed;
            for (uint32_t id : gen) {
                fed.push_back(id);
                w.update(fed);
                wref.update_reference(fed);
            }
            const bool ref_match = (sse_raw == ref_raw);
            w.close(fin);
            const bool resp_r = resp_sse.find("\"type\": \"reasoning\"") != std::string::npos;
            const bool resp_m = resp_sse.find("\"type\": \"message\"") != std::string::npos;
            const bool ok = ref_match && fin.reasoning == exp_r && fin.text == exp_c &&
                            fin.tool_calls.size() == exp_calls && fin.finish_reason == exp_reason &&
                            sse_r == exp_r && sse_c == exp_c &&
                            resp_r == !exp_r.empty() && resp_m == !exp_c.empty();
            if (!ok) {
                std::printf("INKLING_SSE_FAIL [%s]: ref=%d fin(r='%s', c='%s', calls=%zu, fr='%s') sse(r='%s', c='%s') resp(r=%d, m=%d)\n",
                            label, int(ref_match), fin.reasoning.c_str(), fin.text.c_str(), fin.tool_calls.size(),
                            fin.finish_reason.c_str(), sse_r.c_str(), sse_c.c_str(), int(resp_r), int(resp_m));
                ++final_failures;
            }
        };

        // 1) Genuine thinking block cut at max_tokens containing {"name":
        {
            const std::string think_txt = R"(I should call write{"name":"write","args":{)";
            std::vector<uint32_t> gen = {257, 258};
            for (auto b : bytes(think_txt)) gen.push_back(b);
            run_inkling_sse("cut_thinking_with_call_json", gen, think_txt, "", 0, "length");
        }
        // 2) Direct tool call with thinking=true cut before <|end_message|>
        {
            std::vector<uint32_t> gen = {257};
            for (auto b : bytes("write")) gen.push_back(b);
            gen.push_back(261);
            for (auto b : bytes(R"({"name":"write","args":{"text":"half)")) gen.push_back(b);
            run_inkling_sse("direct_cut_tool_call_thinking_on", gen, "",
                            R"(write{"name":"write","args":{"text":"half)", 0, "length");
        }
        // 3) Direct completed tool call + cut partial second opener write{"name
        {
            std::vector<uint32_t> gen = {257};
            for (auto b : bytes("ls")) gen.push_back(b);
            gen.push_back(261);
            for (auto b : bytes(R"({"name":"ls","args":{"dir":"a"}})")) gen.push_back(b);
            gen.push_back(259);
            gen.push_back(257);
            for (auto b : bytes("write")) gen.push_back(b);
            gen.push_back(261);
            for (auto b : bytes(R"({"name)")) gen.push_back(b);
            run_inkling_sse("direct_complete_plus_cut_partial_opener", gen, "", R"(write{"name)", 1, "length");
        }
        so = saved_so;
    }
    // Mistral Tekken v15 SSE streaming regressions (#648 review):
    // cut calls at length preserve raw cut segment cleanly in content, while stop-text cuts strip it.
    {
        std::vector<int> bs;
        for (int b = 33; b < 127; ++b) bs.push_back(b);
        for (int b = 161; b < 173; ++b) bs.push_back(b);
        for (int b = 174; b < 256; ++b) bs.push_back(b);
        std::vector<uint32_t> code(256);
        for (int b : bs) code[b] = uint32_t(b);
        int extra = 0;
        for (int b = 0; b < 256; ++b) if (std::find(bs.begin(), bs.end(), b) == bs.end()) code[b] = 256 + extra++;
        std::vector<std::string> mtoks;
        std::vector<int32_t> mtypes;
        for (int b = 0; b < 256; ++b) { mtoks.push_back(utf8(code[b])); mtypes.push_back(1); }
        // 256: EOS, 257: [THINK], 258: [/THINK], 259: [TOOL_CALLS], 260: [ARGS]
        for (const char * t : {"</s>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"}) {
            mtoks.push_back(t);
            mtypes.push_back(3);
        }
        GgufWriter mw;
        mw.kv_str("general.architecture", "qwen35");
        mw.kv_str("tokenizer.ggml.model", "gpt2");
        mw.kv_str("tokenizer.ggml.pre", "qwen35");
        mw.kv_strs("tokenizer.ggml.tokens", mtoks);
        mw.kv_i32s("tokenizer.ggml.token_type", mtypes);
        mw.kv_strs("tokenizer.ggml.merges", {});
        mw.kv_u32("tokenizer.ggml.eos_token_id", 256);
        const auto mpath = dir.string() + "/mock_mistral_stream.gguf";
        mw.write(mpath);
        tqllm::Tokenizer mtok;
        mtok.load(mpath);

        auto & so = tqserve::serve_options();
        const auto saved_so = so;
        so.mistral_tools = true;
        so.think_open = "[THINK]";
        so.think_close = "[/THINK]";
        so.think_off.clear();

        auto run_mistral_sse = [&](const char * label, const std::vector<uint32_t> & gen,
                                   const std::vector<std::string> & stops,
                                   const std::string & exp_c, size_t exp_calls, const char * exp_reason) {
            tqserve::ChatRequest req;
            req.chat = true;
            req.thinking = false;
            req.tools = true;
            req.stop = stops;
            req.max_tokens = uint32_t(gen.size());
            tqserve::DecodeResult fin;
            tqserve::finish(mtok, req, gen, fin);
            std::string sse_c, sse_raw, ref_raw;
            tqserve::StreamWriter w(mtok, req, "mistral", [&](const std::string & s) {
                sse_raw += s;
                append_content(sse_c, s, true);
                return true;
            });
            tqserve::StreamWriter wref(mtok, req, "mistral", [&](const std::string & s) { ref_raw += s; return true; });
            std::vector<uint32_t> fed;
            for (uint32_t id : gen) {
                fed.push_back(id);
                w.update(fed);
                wref.update_reference(fed);
            }
            const bool ref_match = (sse_raw == ref_raw);
            w.close(fin);
            const bool ok = ref_match && fin.text == exp_c && fin.tool_calls.size() == exp_calls &&
                            fin.finish_reason == exp_reason && sse_c == exp_c &&
                            sse_raw.find(std::string("\"finish_reason\":\"") + exp_reason + "\"") != std::string::npos;
            if (!ok) {
                std::printf("MISTRAL_SSE_FAIL [%s]: ref=%d fin(c='%s', calls=%zu, fr='%s') sse(c='%s')\n",
                            label, int(ref_match), fin.text.c_str(), fin.tool_calls.size(), fin.finish_reason.c_str(), sse_c.c_str());
                ++final_failures;
            }
        };

        {
            std::vector<uint32_t> gen = bytes("Sure! ");
            gen.push_back(259);
            for (auto b : bytes("get_weather")) gen.push_back(b);
            gen.push_back(260);
            for (auto b : bytes(R"({"city":"Par)")) gen.push_back(b);
            run_mistral_sse("solo_cut_with_prose", gen, {}, "Sure!\nget_weather{\"city\":\"Par", 0, "length");
        }
        {
            std::vector<uint32_t> gen = bytes("Hi. ");
            gen.push_back(259);
            for (auto b : bytes("ls")) gen.push_back(b);
            gen.push_back(260);
            for (auto b : bytes(R"({"dir":"a"})")) gen.push_back(b);
            gen.push_back(259);
            for (auto b : bytes("write")) gen.push_back(b);
            gen.push_back(260);
            for (auto b : bytes(R"({"text":"ha)")) gen.push_back(b);
            run_mistral_sse("complete_plus_cut_second", gen, {}, "Hi.\nwrite{\"text\":\"ha", 1, "length");
        }
        {
            std::vector<uint32_t> gen = bytes("Sure! ");
            gen.push_back(259);
            for (auto b : bytes("get_weather")) gen.push_back(b);
            gen.push_back(260);
            for (auto b : bytes(R"({"city":"STOP"})")) gen.push_back(b);
            run_mistral_sse("stop_cut_strips", gen, {"STOP"}, "Sure!", 0, "stop");
        }
        so = saved_so;
    }
    std::filesystem::remove_all(dir);
    const bool ok = failures == 0 && final_failures == 0 && linear && eog_ok;
    std::puts(ok ? "STREAM_INCREMENTAL_PASS" : "STREAM_INCREMENTAL_FAIL");
    return ok ? 0 : 1;
}
