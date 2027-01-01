// Unit tests for Tekken v15 (tekken-num3) pre-tokenizer, Maya-L auto-detect,
// Mistral [THINK]/[/THINK]/[TOOL_CALLS]/[ARGS] serving & StreamWriter, and NemoChonk Jinja effort detection.
#include "jinja_template.hpp"
#include "os_file.hpp"
#include "session.hpp"
#include "tqllm/tokenizer.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::abort();                                                                       \
        }                                                                                       \
    } while (0)

namespace {

// Minimal GGUF v3 writer for synthetic tokenizer fixtures
struct MiniGguf {
    std::vector<char> body;
    uint64_t n_kv = 0;

    template <typename T>
    void put(T v) {
        const size_t at = body.size();
        body.resize(at + sizeof(T));
        std::memcpy(body.data() + at, &v, sizeof(T));
    }
    void put_str(const std::string & s) {
        put<uint64_t>(s.size());
        body.insert(body.end(), s.begin(), s.end());
    }
    void kv_str(const std::string & k, const std::string & v) {
        ++n_kv;
        put_str(k);
        put<uint32_t>(8);  // GGUF_TYPE_STRING
        put_str(v);
    }
    void kv_u32(const std::string & k, uint32_t v) {
        ++n_kv;
        put_str(k);
        put<uint32_t>(4);  // GGUF_TYPE_UINT32
        put<uint32_t>(v);
    }
    void kv_bool(const std::string & k, bool v) {
        ++n_kv;
        put_str(k);
        put<uint32_t>(7);  // GGUF_TYPE_BOOL
        put<uint8_t>(v ? 1 : 0);
    }
    void kv_str_arr(const std::string & k, const std::vector<std::string> & arr) {
        ++n_kv;
        put_str(k);
        put<uint32_t>(9);  // GGUF_TYPE_ARRAY
        put<uint32_t>(8);  // element type STRING
        put<uint64_t>(arr.size());
        for (const auto & s : arr) put_str(s);
    }
    void kv_i32_arr(const std::string & k, const std::vector<int32_t> & arr) {
        ++n_kv;
        put_str(k);
        put<uint32_t>(9);  // GGUF_TYPE_ARRAY
        put<uint32_t>(5);  // element type INT32
        put<uint64_t>(arr.size());
        for (int32_t v : arr) put<int32_t>(v);
    }
    void write(const std::filesystem::path & path) const {
        std::ofstream out(path, std::ios::binary);
        CHECK(out.good());
        const uint32_t magic = 0x46554747u, ver = 3;
        const uint64_t n_tensors = 0;
        out.write(reinterpret_cast<const char *>(&magic), 4);
        out.write(reinterpret_cast<const char *>(&ver), 4);
        out.write(reinterpret_cast<const char *>(&n_tensors), 8);
        out.write(reinterpret_cast<const char *>(&n_kv), 8);
        out.write(body.data(), std::streamsize(body.size()));
        CHECK(out.good());
    }
};

// GPT-2 byte-to-unicode table for printable ASCII + basic specials
std::string gpt2_encode_ascii(const std::string & s) {
    std::string out;
    for (unsigned char c : s) {
        if (c == ' ') out += "\xC4\xA0";  // U+0120 (GPT-2 space)
        else if (c == '\n') out += "\xC4\x8A";  // U+010A (GPT-2 newline)
        else out.push_back(char(c));
    }
    return out;
}

std::filesystem::path write_tekken_gguf(const std::filesystem::path & path, const std::string & pre,
                                        bool add_maya_tekken_json, bool with_arch = true) {
    MiniGguf g;
    if (with_arch) g.kv_str("general.architecture", "nemochonk");
    g.kv_str("tokenizer.ggml.model", "gpt2");
    g.kv_str("tokenizer.ggml.pre", pre);
    g.kv_bool("tokenizer.ggml.ignore_merges", true);
    if (add_maya_tekken_json) {
        g.kv_str("nemochonk.tekken_config_json",
                 R"JSON({"pattern":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))"})JSON");
    }

    // Build vocabulary:
    // 0: <unk>, 1: <s>, 2: </s>, 3: [THINK], 4: [/THINK], 5: [TOOL_CALLS], 6: [ARGS]
    // 7..134: printable ASCII bytes + space/newline
    // extra multi-char tokens for testing 3-digit grouping and words/JSON
    std::vector<std::string> tokens = {
        "<unk>", "<s>", "</s>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"
    };
    std::vector<int32_t> types = {3, 3, 3, 3, 3, 3, 3};

    auto add_tok = [&](const std::string & raw) {
        tokens.push_back(gpt2_encode_ascii(raw));
        types.push_back(1);
    };
    // All single ASCII chars 32..126 + '\n'
    for (int c = 32; c <= 126; ++c) add_tok(std::string(1, char(c)));
    add_tok("\n");
    // Multi-digit tokens: 12, 23, 34, 45, 56, 67, 123, 234, 345, 456, 567
    for (const char * s : {"12", "23", "34", "45", "56", "67", "123", "234", "345", "456", "567", "789",
                           "Sure!", "reason", "get_weather", "get_time", "Paris", "UTC"}) {
        add_tok(s);
    }

    g.kv_str_arr("tokenizer.ggml.tokens", tokens);
    g.kv_i32_arr("tokenizer.ggml.token_type", types);
    g.kv_u32("tokenizer.ggml.bos_token_id", 1);
    g.kv_u32("tokenizer.ggml.eos_token_id", 2);
    g.kv_bool("tokenizer.ggml.add_bos_token", false);
    g.write(path);
    return path;
}

void check_num3_grouping(const tqllm::Tokenizer & tok) {
    // 1234 -> "1" + "234" (2 tokens, NOT "123" + "4"!)
    const auto t1234 = tok.encode("1234");
    CHECK(t1234.size() == 2);
    CHECK(tok.decode({t1234[0]}) == "1");
    CHECK(tok.decode({t1234[1]}) == "234");

    // 12345 -> "12" + "345"
    const auto t12345 = tok.encode("12345");
    CHECK(t12345.size() == 2);
    CHECK(tok.decode({t12345[0]}) == "12");
    CHECK(tok.decode({t12345[1]}) == "345");

    // 123456 -> "123" + "456"
    const auto t123456 = tok.encode("123456");
    CHECK(t123456.size() == 2);
    CHECK(tok.decode({t123456[0]}) == "123");
    CHECK(tok.decode({t123456[1]}) == "456");

    // 1234567 -> "1" + "234" + "567"
    const auto t1234567 = tok.encode("1234567");
    CHECK(t1234567.size() == 3);
    CHECK(tok.decode({t1234567[0]}) == "1");
    CHECK(tok.decode({t1234567[1]}) == "234");
    CHECK(tok.decode({t1234567[2]}) == "567");

    // Special token IDs
    CHECK(tok.special_id("[THINK]") == 3u);
    CHECK(tok.special_id("[/THINK]") == 4u);
    CHECK(tok.special_id("[TOOL_CALLS]") == 5u);
    CHECK(tok.special_id("[ARGS]") == 6u);

    // Long numeric run (10,000 digits): must run in O(n) and group as 1 + 3333 * 3 digits.
    std::string big;
    big.reserve(10000);
    big = "1";
    for (int i = 0; i < 3333; ++i) big += "123";
    const auto tbig = tok.encode(big);
    CHECK(tbig.size() == 3334u);
    CHECK(tok.decode({tbig[0]}) == "1");
    CHECK(tok.decode({tbig[1]}) == "123");
    CHECK(tok.decode({tbig.back()}) == "123");
}

void test_mistral_serving(const tqllm::Tokenizer & tok) {
    auto & so = tqserve::serve_options();
    const auto saved_so = so;
    so.think_open = "[THINK]";
    so.think_close = "[/THINK]";
    so.think_off = "[THINK][/THINK]";
    so.think_off_without_tools = true;
    so.mistral_tools = true;
    so.mistral_effort = true;
    so.verbatim_effort = true;

    // Sequence: [THINK] reason [/THINK] Sure! [TOOL_CALLS] get_weather [ARGS] {"city":"Paris"} [TOOL_CALLS] get_time [ARGS] {"tz":"UTC"} </s>
    std::vector<uint32_t> gen;
    auto push = [&](const std::vector<uint32_t> & v) { gen.insert(gen.end(), v.begin(), v.end()); };
    gen.push_back(tok.special_id("[THINK]"));
    push(tok.encode("reason"));
    gen.push_back(tok.special_id("[/THINK]"));
    push(tok.encode("Sure!"));
    gen.push_back(tok.special_id("[TOOL_CALLS]"));
    push(tok.encode("get_weather"));
    gen.push_back(tok.special_id("[ARGS]"));
    push(tok.encode(R"({"city":"Paris"})"));
    gen.push_back(tok.special_id("[TOOL_CALLS]"));
    push(tok.encode("get_time"));
    gen.push_back(tok.special_id("[ARGS]"));
    push(tok.encode(R"({"tz":"UTC"})"));
    gen.push_back(tok.eos_id());

    tqserve::ChatRequest req;
    req.chat = true;
    req.tools = true;
    req.thinking = true;
    req.max_tokens = 256;

    tqserve::DecodeResult res;
    tqserve::finish(tok, req, gen, res);
    CHECK(res.reasoning == "reason");
    CHECK(res.text == "Sure!");
    CHECK(res.finish_reason == "tool_calls");
    CHECK(res.tool_calls.size() == 2);
    CHECK(res.tool_calls[0].name == "get_weather");
    CHECK(res.tool_calls[0].arguments == R"({"city":"Paris"})");
    CHECK(res.tool_calls[1].name == "get_time");
    CHECK(res.tool_calls[1].arguments == R"({"tz":"UTC"})");

    // Verify StreamWriter holds back everything once [TOOL_CALLS] arrives and emits tool_calls in close().
    std::string sse;
    std::string streamed_reasoning, streamed_content;
    tqserve::StreamWriter sw(tok, req, "nemochonk", [&](const std::string & chunk) {
        sse += chunk;
        if (chunk.rfind("data: {", 0) == 0) {
            const auto nl = chunk.find('\n');
            const std::string body = chunk.substr(6, nl == std::string::npos ? std::string::npos : nl - 6);
            const auto j = tqllm::parse_json(body);
            if (const auto * ch = j.get("choices"); ch && ch->kind == tqllm::Json::Array && !ch->arr.empty()) {
                if (const auto * d = ch->arr[0].get("delta"); d && d->kind == tqllm::Json::Object) {
                    if (const auto * rc = d->get("reasoning_content"); rc && rc->kind == tqllm::Json::String)
                        streamed_reasoning += rc->str;
                    if (const auto * c = d->get("content"); c && c->kind == tqllm::Json::String)
                        streamed_content += c->str;
                }
            }
        }
        return true;
    });
    for (size_t k = 1; k <= gen.size(); ++k) {
        CHECK(sw.update(std::vector<uint32_t>(gen.begin(), gen.begin() + ptrdiff_t(k))));
    }
    // Before close(), neither tool name nor args JSON may leak into streamed content!
    CHECK(sse.find("get_weather") == std::string::npos);
    CHECK(sse.find("Paris") == std::string::npos);
    CHECK(streamed_reasoning == "reason");
    CHECK(streamed_content == "Sure!");
    CHECK(sw.close(res));
    CHECK(sse.find("\"tool_calls\"") != std::string::npos);
    CHECK(sse.find("get_weather") != std::string::npos);
    CHECK(sse.find("get_time") != std::string::npos);
    CHECK(sse.find("\"id\":\"call_0\"") == std::string::npos);  // an id that would come back in the next answer

    // Check Jinja template effort detection + parse_request mapping for NemoChonk's low/high/max template
    const std::string tmpl = R"(
        {%- set effort = reasoning_effort | default('high', true) -%}
        {%- if effort not in ['low', 'high', 'max'] -%}
            {{- raise_exception('reasoning_effort must be low, high or max') -}}
        {%- endif -%}
        {{- '[MODEL_SETTINGS]' + ({'reasoning_effort': effort} | tojson) + '[/MODEL_SETTINGS][INST]' + messages[0].content + '[/INST]' -}}
    )";
    const auto te = tqserve::detect_template_effort(tmpl);
    CHECK(te.has_effort);
    CHECK(te.has_max);
    CHECK(te.verbatim);
    CHECK(te.default_effort == "high");

    auto tpl = std::make_shared<tqserve::JinjaTemplate>(tmpl);
    const auto renderer = tqserve::chat_parts_renderer(tpl, "<s>", "</s>");
    {
        const auto pr = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"medium"})",
            64, "", true, true, "high", &renderer, nullptr);
        CHECK(pr.ok);
        CHECK(!pr.thinking);  // prompt ends with [/INST], not [THINK]
        CHECK(pr.prompt_text.find("\"high\"") != std::string::npos);
    }
    {
        const auto pr = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"xhigh"})",
            64, "", true, true, "high", &renderer, nullptr);
        CHECK(pr.ok);
        CHECK(!pr.thinking);
        CHECK(pr.prompt_text.find("\"max\"") != std::string::npos);
    }
    // When req.thinking == false (NemoChonk prompt ends with [/INST]):
    //   1) [THINK]...[/THINK]answer still splits cleanly via opens_thinking()
    //   2) Direct answer without [THINK] stays in content (not trapped in reasoning_content!)
    {
        tqserve::ChatRequest req_auto = req;
        req_auto.thinking = false;
        tqserve::DecodeResult r1;
        tqserve::finish(tok, req_auto, gen, r1);
        CHECK(r1.reasoning == "reason");
        CHECK(r1.text == "Sure!");
        CHECK(r1.tool_calls.size() == 2);

        std::vector<uint32_t> direct = tok.encode("Sure!");
        direct.push_back(tok.eos_id());
        tqserve::DecodeResult r2;
        tqserve::finish(tok, req_auto, direct, r2);
        CHECK(r2.reasoning.empty());
        CHECK(r2.text == "Sure!");
        CHECK(r2.finish_reason == "stop");
    }

    // Stop boundary before [TOOL_CALLS]: tool call must NOT escape STOP (both finish() and StreamWriter).
    {
        std::vector<uint32_t> stopped;
        auto push_s = [&](const std::vector<uint32_t> & v) { stopped.insert(stopped.end(), v.begin(), v.end()); };
        push_s(tok.encode("Sure! STOP"));
        stopped.push_back(tok.special_id("[TOOL_CALLS]"));
        push_s(tok.encode("get_weather"));
        stopped.push_back(tok.special_id("[ARGS]"));
        push_s(tok.encode(R"({"city":"Paris"})"));
        stopped.push_back(tok.eos_id());

        tqserve::ChatRequest sreq = req;
        sreq.thinking = false;
        sreq.stop = {"STOP"};
        tqserve::DecodeResult sres;
        tqserve::finish(tok, sreq, stopped, sres);
        CHECK(sres.finish_reason == "stop");
        CHECK(sres.tool_calls.empty());
        CHECK(sres.text == "Sure!");

        std::string s_sse, s_content;
        tqserve::StreamWriter sw2(tok, sreq, "nemochonk", [&](const std::string & chunk) {
            s_sse += chunk;
            if (chunk.rfind("data: {", 0) == 0) {
                const auto nl = chunk.find('\n');
                const auto j = tqllm::parse_json(chunk.substr(6, nl == std::string::npos ? std::string::npos : nl - 6));
                if (const auto * ch = j.get("choices"); ch && ch->kind == tqllm::Json::Array && !ch->arr.empty())
                    if (const auto * d = ch->arr[0].get("delta"); d && d->kind == tqllm::Json::Object)
                        if (const auto * c = d->get("content"); c && c->kind == tqllm::Json::String) s_content += c->str;
            }
            return true;
        });
        for (size_t k = 1; k <= stopped.size(); ++k)
            CHECK(sw2.update(std::vector<uint32_t>(stopped.begin(), stopped.begin() + ptrdiff_t(k))));
        CHECK(sw2.close(sres));
        CHECK(s_content == "Sure!");
        CHECK(s_sse.find("get_weather") == std::string::npos);
        CHECK(s_sse.find("\"tool_calls\"") == std::string::npos);
    }

    // A call cut by the token limit must NOT be emitted as a tool call; a finished one always is, also with malformed JSON.
    {
        std::vector<uint32_t> trunc;
        auto push_t = [&](const std::vector<uint32_t> & v) { trunc.insert(trunc.end(), v.begin(), v.end()); };
        trunc.push_back(tok.special_id("[TOOL_CALLS]"));
        push_t(tok.encode("get_weather"));
        tqserve::ChatRequest treq = req;
        treq.thinking = false;
        treq.max_tokens = uint32_t(trunc.size());
        tqserve::DecodeResult tres;
        tqserve::finish(tok, treq, trunc, tres);
        CHECK(tres.tool_calls.empty());
        CHECK(tres.finish_reason == "length");
        CHECK(tres.text == "get_weather");

        trunc.push_back(tok.special_id("[ARGS]"));
        push_t(tok.encode(R"({"city":"Par)"));
        treq.max_tokens = uint32_t(trunc.size());
        tqserve::DecodeResult bres;
        tqserve::finish(tok, treq, trunc, bres);
        CHECK(bres.tool_calls.empty());
        CHECK(bres.finish_reason == "length");
        CHECK(bres.text == R"(get_weather{"city":"Par)");

        // Truncated name.empty() call with preceding prose preserves raw cut segment separated by newline.
        std::vector<uint32_t> empty_name = tok.encode("Sure! ");
        empty_name.push_back(tok.special_id("[TOOL_CALLS]"));
        empty_name.push_back(tok.special_id("[ARGS]"));
        for (uint32_t id : tok.encode(R"({"city":"Par)")) empty_name.push_back(id);
        treq.max_tokens = uint32_t(empty_name.size());
        tqserve::DecodeResult enres;
        tqserve::finish(tok, treq, empty_name, enres);
        CHECK(enres.tool_calls.empty());
        CHECK(enres.finish_reason == "length");
        CHECK(enres.text == "Sure!\n{\"city\":\"Par");

        // Valid 1st call + truncated 2nd call must preserve finish_reason == "length" and cut segment text.
        std::vector<uint32_t> trunc2;
        auto push_t2 = [&](const std::vector<uint32_t> & v) { trunc2.insert(trunc2.end(), v.begin(), v.end()); };
        trunc2.push_back(tok.special_id("[TOOL_CALLS]"));
        push_t2(tok.encode("get_weather"));
        trunc2.push_back(tok.special_id("[ARGS]"));
        push_t2(tok.encode(R"({"city":"Paris"})"));
        trunc2.push_back(tok.special_id("[TOOL_CALLS]"));
        push_t2(tok.encode("get_time"));
        trunc2.push_back(tok.special_id("[ARGS]"));
        push_t2(tok.encode(R"({"tz":"UT)"));
        treq.max_tokens = uint32_t(trunc2.size());
        tqserve::DecodeResult bres2;
        tqserve::finish(tok, treq, trunc2, bres2);
        CHECK(bres2.tool_calls.size() == 1);
        CHECK(bres2.finish_reason == "length");
        CHECK(bres2.text == R"(get_time{"tz":"UT)");

        // StreamWriter SSE matches finish() on prose + solo cut call and prose + valid 1st + cut 2nd call.
        for (const bool with_first : {false, true}) {
            std::vector<uint32_t> seq = tok.encode("Sure! ");
            if (with_first) {
                seq.push_back(tok.special_id("[TOOL_CALLS]"));
                for (uint32_t id : tok.encode("get_weather")) seq.push_back(id);
                seq.push_back(tok.special_id("[ARGS]"));
                for (uint32_t id : tok.encode(R"({"city":"Paris"})")) seq.push_back(id);
            }
            seq.push_back(tok.special_id("[TOOL_CALLS]"));
            for (uint32_t id : tok.encode("get_time")) seq.push_back(id);
            seq.push_back(tok.special_id("[ARGS]"));
            for (uint32_t id : tok.encode(R"({"tz":"UT)")) seq.push_back(id);
            tqserve::ChatRequest s_req = req;
            s_req.thinking = false;
            s_req.max_tokens = uint32_t(seq.size());
            tqserve::DecodeResult s_fin;
            tqserve::finish(tok, s_req, seq, s_fin);
            std::string sse_content, sse_raw;
            tqserve::StreamWriter sw_cut(tok, s_req, "nemochonk", [&](const std::string & chunk) {
                sse_raw += chunk;
                if (chunk.rfind("data: {", 0) != 0) return true;
                const auto nl = chunk.find('\n');
                const auto j = tqllm::parse_json(chunk.substr(6, nl == std::string::npos ? std::string::npos : nl - 6));
                if (const auto * ch = j.get("choices"); ch && !ch->arr.empty())
                    if (const auto * d = ch->arr[0].get("delta"))
                        if (const auto * c = d->get("content"); c && c->kind == tqllm::Json::String) sse_content += c->str;
                return true;
            });
            for (size_t k = 1; k <= seq.size(); ++k)
                CHECK(sw_cut.update(std::vector<uint32_t>(seq.begin(), seq.begin() + ptrdiff_t(k))));
            CHECK(sw_cut.close(s_fin));
            CHECK(s_fin.tool_calls.size() == size_t(with_first ? 1 : 0));
            CHECK(s_fin.finish_reason == "length");
            CHECK(s_fin.text == "Sure!\nget_time{\"tz\":\"UT");
            CHECK(sse_content == s_fin.text);
            CHECK(sse_raw.find("\"finish_reason\":\"length\"") != std::string::npos);
        }

        // Stop string inside args ("Paris") must stop with zero calls (truncated JSON at stop).
        std::vector<uint32_t> span_stop;
        auto push_sp = [&](const std::vector<uint32_t> & v) { span_stop.insert(span_stop.end(), v.begin(), v.end()); };
        span_stop.push_back(tok.special_id("[TOOL_CALLS]"));
        push_sp(tok.encode("get_weather"));
        span_stop.push_back(tok.special_id("[ARGS]"));
        push_sp(tok.encode(R"({"city":"Paris"})"));
        span_stop.push_back(tok.eos_id());
        tqserve::ChatRequest spreq = req;
        spreq.thinking = false;
        spreq.stop = {"Paris"};
        tqserve::DecodeResult spres;
        tqserve::finish(tok, spreq, span_stop, spres);
        CHECK(spres.finish_reason == "stop");
        CHECK(spres.tool_calls.empty());

        // Malformed Mistral call containing Qwen XML must NOT fall back to Qwen extract_tool_calls.
        std::vector<uint32_t> xml_in_mistral;
        auto push_xm = [&](const std::vector<uint32_t> & v) { xml_in_mistral.insert(xml_in_mistral.end(), v.begin(), v.end()); };
        xml_in_mistral.push_back(tok.special_id("[TOOL_CALLS]"));
        push_xm(tok.encode("get_weather"));
        xml_in_mistral.push_back(tok.special_id("[ARGS]"));
        push_xm(tok.encode("<function=get_time></function>"));
        xml_in_mistral.push_back(tok.eos_id());
        tqserve::DecodeResult xmres;
        tqserve::finish(tok, treq, xml_in_mistral, xmres);
        CHECK(xmres.tool_calls.size() == 1);
        CHECK(xmres.tool_calls[0].name == "get_weather");
        CHECK(xmres.tool_calls[0].arguments == "<function=get_time></function>");
        CHECK(xmres.finish_reason == "tool_calls");

        // Plain prose containing Qwen XML <function=...> under mistral_tools must stay literal prose (no XML fallback).
        std::vector<uint32_t> plain_xml = tok.encode("Example: <function=get_time></function>");
        plain_xml.push_back(tok.eos_id());
        tqserve::DecodeResult pxres;
        tqserve::finish(tok, treq, plain_xml, pxres);
        CHECK(pxres.tool_calls.empty());
        CHECK(pxres.text.find("<function=get_time>") != std::string::npos);

        // Stop string spanning a stripped [TOOL_CALLS] or [ARGS] boundary must NOT falsely match
        // on EITHER complete or truncated calls (preserving finish_reason == "length" on truncation!).
        std::vector<uint32_t> bnd_stop;
        auto push_bs = [&](const std::vector<uint32_t> & v) { bnd_stop.insert(bnd_stop.end(), v.begin(), v.end()); };
        push_bs(tok.encode("AB"));
        bnd_stop.push_back(tok.special_id("[TOOL_CALLS]"));
        push_bs(tok.encode("CD"));
        bnd_stop.push_back(tok.special_id("[ARGS]"));
        push_bs(tok.encode(R"({"k":1})"));
        bnd_stop.push_back(tok.eos_id());
        tqserve::ChatRequest bsreq = treq;
        bsreq.stop = {"ABCD", "CD{\"k\""};
        tqserve::DecodeResult bsres;
        tqserve::finish(tok, bsreq, bnd_stop, bsres);
        CHECK(bsres.finish_reason == "tool_calls");
        CHECK(bsres.tool_calls.size() == 1);
        CHECK(bsres.tool_calls[0].name == "CD");

        std::vector<uint32_t> trunc_bnd;
        for (uint32_t id : tok.encode("AB")) trunc_bnd.push_back(id);
        trunc_bnd.push_back(tok.special_id("[TOOL_CALLS]"));
        for (uint32_t id : tok.encode("CD")) trunc_bnd.push_back(id);
        tqserve::ChatRequest tbreq = treq;
        tbreq.stop = {"ABCD"};
        tbreq.max_tokens = uint32_t(trunc_bnd.size());
        tbreq.continuation = 1;
        tqserve::DecodeResult tbres;
        tqserve::finish(tok, tbreq, trunc_bnd, tbres);
        CHECK(tbres.finish_reason == "length");  // Phase 2 must NOT be aborted by cross-boundary stop!

        // Complete tool call right at Phase 1 budget cap (continuation == 1, no EOS) must keep "length" so Phase 2 runs!
        std::vector<uint32_t> p1_full_call;
        p1_full_call.push_back(tok.special_id("[TOOL_CALLS]"));
        for (uint32_t id : tok.encode("get_weather")) p1_full_call.push_back(id);
        p1_full_call.push_back(tok.special_id("[ARGS]"));
        for (uint32_t id : tok.encode(R"({"city":"Paris"})")) p1_full_call.push_back(id);
        tqserve::ChatRequest p1_creq = treq;
        p1_creq.max_tokens = uint32_t(p1_full_call.size());
        p1_creq.continuation = 1;
        tqserve::DecodeResult p1_cres;
        tqserve::finish(tok, p1_creq, p1_full_call, p1_cres);
        CHECK(p1_cres.finish_reason == "length");

        // RFC 8259 invalid numeric JSON (leading zero {"n":01}) is malformed: the client gets the arguments as written.
        std::vector<uint32_t> bad_num;
        auto push_bn = [&](const std::vector<uint32_t> & v) { bad_num.insert(bad_num.end(), v.begin(), v.end()); };
        bad_num.push_back(tok.special_id("[TOOL_CALLS]"));
        push_bn(tok.encode("get_weather"));
        bad_num.push_back(tok.special_id("[ARGS]"));
        push_bn(tok.encode(R"({"n":01})"));
        bad_num.push_back(tok.eos_id());
        tqserve::DecodeResult bnres;
        tqserve::finish(tok, treq, bad_num, bnres);
        CHECK(bnres.tool_calls.size() == 1);
        CHECK(bnres.tool_calls[0].arguments == R"({"n":01})");
        CHECK(bnres.finish_reason == "tool_calls");

        // A malformed call does not take the calls behind it with it, in a finished and in a cut reply.
        const auto add_call = [&](std::vector<uint32_t> & v, const char * name, const char * args) {
            v.push_back(tok.special_id("[TOOL_CALLS]"));
            for (uint32_t id : tok.encode(name)) v.push_back(id);
            if (!args) return;
            v.push_back(tok.special_id("[ARGS]"));
            for (uint32_t id : tok.encode(args)) v.push_back(id);
        };
        std::vector<uint32_t> three;
        add_call(three, "get_weather", R"({"city":"Paris")");  // the closing brace is missing
        add_call(three, "get_time", R"({"tz":"UTC"})");
        add_call(three, "list_all", "");
        tqserve::DecodeResult cut3;
        treq.max_tokens = uint32_t(three.size());
        tqserve::finish(tok, treq, three, cut3);
        CHECK(cut3.tool_calls.size() == 2);
        CHECK(cut3.finish_reason == "length");
        three.push_back(tok.eos_id());
        treq.max_tokens = uint32_t(three.size()) + 8;
        tqserve::DecodeResult all3;
        tqserve::finish(tok, treq, three, all3);
        CHECK(all3.tool_calls.size() == 3);
        CHECK(all3.tool_calls[0].arguments == R"({"city":"Paris")");
        CHECK(all3.tool_calls[1].arguments == R"({"tz":"UTC"})");
        CHECK(all3.tool_calls[2].name == "list_all" && all3.tool_calls[2].arguments == "{}");
        CHECK(all3.finish_reason == "tool_calls");

        // Without [ARGS] it is no call: the text stays in the answer, also when streamed.
        std::vector<uint32_t> no_args = tok.encode("Sure! ");
        add_call(no_args, R"(get_weather{"city":"Paris"})", nullptr);
        no_args.push_back(tok.eos_id());
        tqserve::DecodeResult nares;
        tqserve::finish(tok, treq, no_args, nares);
        CHECK(nares.tool_calls.empty());
        CHECK(nares.finish_reason == "stop");
        CHECK(nares.text == R"(Sure! get_weather{"city":"Paris"})");
        std::string na_content;
        tqserve::StreamWriter na_sw(tok, treq, "nemochonk", [&](const std::string & chunk) {
            const auto nl = chunk.find('\n');
            if (chunk.rfind("data: {", 0) != 0) return true;
            const auto j = tqllm::parse_json(chunk.substr(6, nl == std::string::npos ? std::string::npos : nl - 6));
            if (const auto * ch = j.get("choices"); ch && !ch->arr.empty())
                if (const auto * d = ch->arr[0].get("delta"))
                    if (const auto * c = d->get("content"); c && c->kind == tqllm::Json::String) na_content += c->str;
            return true;
        });
        for (size_t k = 1; k <= no_args.size(); ++k)
            CHECK(na_sw.update(std::vector<uint32_t>(no_args.begin(), no_args.begin() + ptrdiff_t(k))));
        CHECK(na_sw.close(nares));
        CHECK(na_content == nares.text);

        // The client's stop text behind a call of nothing ends the answer: no call after it, none of its text.
        std::vector<uint32_t> stop_ids;
        add_call(stop_ids, "", "before STOP after");
        add_call(stop_ids, "list_all", "{}");
        stop_ids.push_back(tok.eos_id());
        auto sreq = treq;
        sreq.stop = {"STOP"};
        tqserve::DecodeResult sres;
        tqserve::finish(tok, sreq, stop_ids, sres);
        CHECK(sres.tool_calls.empty() && sres.finish_reason == "stop" && sres.text.find("STOP") == std::string::npos);

        // The same reply without an end of its own, at the token limit: the stop text came first.
        std::vector<uint32_t> stop_cut;
        add_call(stop_cut, "", "before STOP after");
        auto lreq = sreq;
        lreq.max_tokens = uint32_t(stop_cut.size());
        tqserve::DecodeResult lres;
        tqserve::finish(tok, lreq, stop_cut, lres);
        CHECK(lres.tool_calls.empty() && lres.finish_reason == "stop");

        // Muse: the client's stop text, or the engine out of K / V pages, inside a call: it does not run and leaves no markup.
        auto & so = tqserve::serve_options();
        const auto saved = so;
        so.mistral_tools = false;
        so.muse_channels = true;
        auto mureq = sreq;
        mureq.chat = true;
        mureq.max_tokens = 4096;
        mureq.prompt_ids.clear();
        mureq.prompt_text = "<|start|>assistant to=user<|message|>";
        const auto half = tok.encode("Hi. <atem:invoke name=\"write\"><atem:parameter name=\"text\">all</atem:parameter>STOP");
        tqserve::DecodeResult ms;
        tqserve::finish(tok, mureq, half, ms);
        CHECK(ms.at_stop_text && ms.tool_calls.empty() && ms.finish_reason == "stop" && ms.text == "Hi.");
        const auto full = tok.encode("Hi. <atem:invoke name=\"write\"><atem:parameter name=\"text\">all</atem:parameter>");
        tqserve::DecodeResult ended, kv;
        tqserve::finish(tok, mureq, full, ended);
        CHECK(ended.tool_calls.size() == 1 && ended.finish_reason == "tool_calls");
#ifndef TQ_OLD_FINISH
        tqserve::finish(tok, mureq, full, kv, 0, true);
        CHECK(kv.tool_calls.empty() && kv.finish_reason == "length" &&
              kv.text == "Hi. <atem:invoke name=\"write\"><atem:parameter name=\"text\">all</atem:parameter>");
#endif
        so = saved;

        // Stop string inside [THINK] must NOT corrupt finish_reason of a truncated tool call after [/THINK].
        std::vector<uint32_t> think_stop;
        auto push_ts = [&](const std::vector<uint32_t> & v) { think_stop.insert(think_stop.end(), v.begin(), v.end()); };
        think_stop.push_back(tok.special_id("[THINK]"));
        push_ts(tok.encode("STOP thinking"));
        think_stop.push_back(tok.special_id("[/THINK]"));
        think_stop.push_back(tok.special_id("[TOOL_CALLS]"));
        push_ts(tok.encode("get_weather"));
        tqserve::ChatRequest tsreq = req;
        tsreq.thinking = false;
        tsreq.stop = {"STOP"};
        tsreq.max_tokens = uint32_t(think_stop.size());
        tqserve::DecodeResult tsres;
        tqserve::finish(tok, tsreq, think_stop, tsres);
        CHECK(tsres.finish_reason == "length");
        CHECK(tsres.tool_calls.empty());

        // StreamWriter::update() must match StreamWriter::update_reference() on Mistral [TOOL_CALLS]
        // (strip "created":... timestamp so test is deterministic across wall-clock second boundaries).
        auto strip_created = [](std::string s) {
            size_t p = 0;
            while ((p = s.find("\"created\":", p)) != std::string::npos) {
                const size_t c = s.find(',', p);
                if (c == std::string::npos) break;
                s.erase(p, c - p);
            }
            return s;
        };
        std::string inc_sse, ref_sse;
        tqserve::ChatRequest mreq = req;
        mreq.thinking = false;
        tqserve::StreamWriter sw_inc(tok, mreq, "nemochonk", [&](const std::string & c) { inc_sse += c; return true; });
        tqserve::StreamWriter sw_ref(tok, mreq, "nemochonk", [&](const std::string & c) { ref_sse += c; return true; });
        for (size_t k = 1; k <= gen.size(); ++k) {
            const std::vector<uint32_t> pfx(gen.begin(), gen.begin() + ptrdiff_t(k));
            CHECK(sw_inc.update(pfx));
            CHECK(sw_ref.update_reference(pfx));
        }
        CHECK(strip_created(inc_sse) == strip_created(ref_sse));
    }

    // Server default_kwargs effort precedence, --reasoning off -> low, numeric effort -> HTTP 400, and budget gating.
    {
        const tqllm::Json srv_kw = tqllm::parse_json(R"({"reasoning_effort":"max"})");
        const auto pr_srv = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"Hi"}]})",
            64, "", true, true, "high", &renderer, &srv_kw);
        CHECK(pr_srv.ok);
        CHECK(pr_srv.prompt_text.find("\"max\"") != std::string::npos);
        CHECK(tqserve::chat_budget_eligible(pr_srv));

        const auto ends_with_closed_think = [](const std::string & s) {
            static constexpr std::string_view kClosed = "[THINK][/THINK]";
            return s.size() >= kClosed.size() && s.compare(s.size() - kClosed.size(), kClosed.size(), kClosed) == 0;
        };
        const auto pr_srv_off = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"Hi"}]})",
            64, "", true, false, "high", &renderer, nullptr);
        CHECK(pr_srv_off.ok);
        CHECK(pr_srv_off.prompt_text.find("\"low\"") != std::string::npos);
        CHECK(ends_with_closed_think(pr_srv_off.prompt_text));
        CHECK(!tqserve::chat_budget_eligible(pr_srv_off));

        const auto pr_off = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"enable_thinking":false}})",
            64, "", true, true, "high", &renderer, nullptr);
        CHECK(pr_off.ok);
        CHECK(pr_off.prompt_text.find("\"low\"") != std::string::npos);
        CHECK(ends_with_closed_think(pr_off.prompt_text));
        CHECK(!tqserve::chat_budget_eligible(pr_off));

        const auto pr_off_tools = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"Hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{}}}],"chat_template_kwargs":{"enable_thinking":false}})",
            64, "", true, true, "high", &renderer, nullptr);
        CHECK(pr_off_tools.ok);
        CHECK(!ends_with_closed_think(pr_off_tools.prompt_text));

        const auto pr_bad = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"bogus"})",
            64, "", true, true, "high", &renderer, nullptr);
        CHECK(!pr_bad.ok);
        CHECK(pr_bad.error.find("low, high or max") != std::string::npos);

        const auto pr_num = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":0})",
            64, "", true, true, "high", &renderer, nullptr);
        CHECK(!pr_num.ok);
        CHECK(pr_num.error.find("low, high or max") != std::string::npos);

        // /v1/completions must NEVER enter thinking-budget logic.
        const auto pr_comp = tqserve::parse_request(
            R"({"prompt":"Hello"})", 64, "", false, true, "high", &renderer, nullptr);
        CHECK(pr_comp.ok);
        CHECK(!tqserve::chat_budget_eligible(pr_comp));

        // Double-quoted ["low","high","max"] template effort detection.
        const auto te_dq = tqserve::detect_template_effort(
            R"({% if reasoning_effort in ["low", "high", "max"] %}{% endif %})");
        CHECK(te_dq.has_effort && te_dq.has_max && te_dq.verbatim);

        // --reasoning off with server default_kwargs reasoning_effort:"high" keeps high & budget eligibility.
        const tqllm::Json srv_high = tqllm::parse_json(R"({"reasoning_effort":"high"})");
        const auto pr_off_kw = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"Hi"}]})",
            64, "", true, false, "high", &renderer, &srv_high);
        CHECK(pr_off_kw.ok);
        CHECK(pr_off_kw.prompt_text.find("\"high\"") != std::string::npos);
        CHECK(!ends_with_closed_think(pr_off_kw.prompt_text));
        CHECK(tqserve::chat_budget_eligible(pr_off_kw));

        // Explicit client enable_thinking:false must NOT be overridden by server default_kwargs reasoning_effort:"high".
        const auto pr_client_off = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"enable_thinking":false}})",
            64, "", true, true, "high", &renderer, &srv_high);
        CHECK(pr_client_off.ok);
        CHECK(pr_client_off.prompt_text.find("\"low\"") != std::string::npos);
        CHECK(!tqserve::chat_budget_eligible(pr_client_off));

        // Non-finite logprob must serialize as RFC 8259 JSON "null", never "-inf".
        tqserve::FirstLogprobs fl_nan;
        fl_nan.ok = true;
        fl_nan.chosen = {1u, -0.5, "a"};
        fl_nan.asked = {{2u, -std::numeric_limits<double>::infinity(), "b"}};
        std::string lp_out = "{";
        tqserve::logprobs_json(lp_out, fl_nan, true);
        lp_out += "\"x\":1}";
        CHECK(lp_out.find("inf") == std::string::npos);
        CHECK(lp_out.find("\"logprob\":null") != std::string::npos);
        (void)tqllm::parse_json(lp_out);  // must be valid JSON

        // budget_phase2_fits must reject prompts that would trip prepare()'s 64-token safety reserve.
        CHECK(tqserve::budget_phase2_fits(1975, 8, 0, 2048));
        CHECK(!tqserve::budget_phase2_fits(1976, 8, 0, 2048));

        // Zero-budget budget_message with [/THINK] must be recorded in literal_ranges and NOT tokenized as control [/THINK].
        auto pr_b0 = pr_srv;
        tqserve::resolve_thinking_budget(pr_b0, 0, "Done [/THINK].", 128);
        CHECK(!pr_b0.thinking);
        CHECK(pr_b0.prompt_text.find("[/INST][THINK]Done [/THINK].[/THINK]") != std::string::npos);
        const auto b0_ids = tok.encode(pr_b0.prompt_text, tqllm::Tokenizer::Specials::all, nullptr,
                                       pr_b0.literal_ranges.empty() ? nullptr : &pr_b0.literal_ranges);
        CHECK(std::count(b0_ids.begin(), b0_ids.end(), tok.special_id("[/THINK]")) == 1);
        CHECK(!b0_ids.empty() && b0_ids.back() == tok.special_id("[/THINK]"));

        // Token-ID Phase-2 thinking-budget continuation: preserves boundary whitespace, first-token logprobs,
        // return_token_ids excluding forced tokens, ignore_eos raw alignment, split tool calls, and StreamWriter::append().
        const auto forced = tqserve::encode_budget_force_close(tok, "Stop [/THINK] now.", "[/THINK]");
        CHECK(!forced.empty() && forced.back() == tok.special_id("[/THINK]"));
        CHECK(std::count(forced.begin(), forced.end(), tok.special_id("[/THINK]")) == 1);

        tqserve::ChatRequest bq = req;
        bq.thinking = false;
        bq.ignore_eos = true;
        bq.return_token_ids = true;
        bq.max_tokens = 64;
        std::vector<uint32_t> p1_ids = {tok.special_id("[THINK]"), tok.eos_id()};
        for (uint32_t id : tok.encode("plan ")) p1_ids.push_back(id);
        std::vector<uint32_t> p2_ids = tok.encode("ok");
        p2_ids.push_back(tok.special_id("[TOOL_CALLS]"));
        for (uint32_t id : tok.encode("get_weather")) p2_ids.push_back(id);
        p2_ids.push_back(tok.special_id("[ARGS]"));
        for (uint32_t id : tok.encode(R"({"city":"Paris"})")) p2_ids.push_back(id);
        auto bq1 = tqserve::make_budget_phase1(bq, {});
        auto bq2 = tqserve::make_budget_phase2(bq, {}, p1_ids, forced, uint32_t(p1_ids.size()));
        CHECK(bq2.top_logprobs == -1 && bq2.readouts.empty());
        tqserve::DecodeResult r1, r2;
        r1.first.ok = true;
        r1.first.chosen = {tok.special_id("[THINK]"), -0.1, "[THINK]"};
        tqserve::finish(tok, bq1, p1_ids, r1);
        tqserve::finish(tok, bq2, p2_ids, r2);
        const auto comb = tqserve::combine_budget_phases(
            tok, bq, r1, r2, forced,
            [](const auto & tk, const auto & rq, const auto & ids, auto & res) { tqserve::finish(tk, rq, ids, res); });
        CHECK(comb.first.ok && comb.first.chosen.id == tok.special_id("[THINK]"));
        CHECK(comb.reasoning == "plan Stop [/THINK] now.");
        CHECK(comb.text == "ok");
        CHECK(comb.tool_calls.size() == 1 && comb.tool_calls[0].name == "get_weather");
        CHECK(comb.token_ids.size() == r1.token_ids.size() + r2.token_ids.size());  // forced tokens excluded

        // StreamWriter::append() under ignore_eos across Phase 1 -> forced -> Phase 2 must switch to content cleanly.
        std::string sse_stream;
        tqserve::StreamWriter sw_b(tok, bq, "nemochonk", [&](const std::string & chunk) { sse_stream += chunk; return true; });
        CHECK(sw_b.update(r1.raw_token_ids));
        CHECK(sw_b.append(forced.data(), forced.size()));
        CHECK(sw_b.append(r2.raw_token_ids.data(), r2.raw_token_ids.size()));
        CHECK(sw_b.close(comb));
        CHECK(sse_stream.find("\"reasoning_content\"") != std::string::npos);
        CHECK(sse_stream.find("\"content\":\"ok\"") != std::string::npos ||
              sse_stream.find("\"content\"") != std::string::npos);
        CHECK(sse_stream.find("\"get_weather\"") != std::string::npos);
    }

    so = saved_so;
}

}  // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("tqllm_test_nemochonk_tok_" + std::to_string(tqllm::os::process_id()));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    // 1. Canonical tekken-num3 GGUF
    const auto p1 = write_tekken_gguf(dir / "tekken_num3.gguf", "tekken-num3", false);
    tqllm::Tokenizer tok1;
    tok1.load(p1.string());
    check_num3_grouping(tok1);

    // 2. Maya-L GGUF (pre="tekken" + nemochonk.tekken_config_json v15 regex auto-detect)
    const auto p2 = write_tekken_gguf(dir / "maya_tekken.gguf", "tekken", true);
    tqllm::Tokenizer tok2;
    tok2.load(p2.string());
    check_num3_grouping(tok2);

    // 2b. Standalone tekken GGUF without general.architecture must load without throwing
    const auto p2b = write_tekken_gguf(dir / "tekken_noarch.gguf", "tekken", false, /*with_arch=*/false);
    tqllm::Tokenizer tok2b;
    tok2b.load(p2b.string());
    CHECK(tok2b.special_id("[THINK]") == 3u);

    // 3. Mistral [THINK] + [TOOL_CALLS]/[ARGS] serving & StreamWriter
    test_mistral_serving(tok1);

    // 4. Muse-1.5 3-state MuseThinkState, multi-segment to=self across budget, thinking_budget=2,
    //    headerless trailing segment exclusion, and <atem:function_calls> tools Phase-2 continuation.
    {
        std::vector<std::string> toks = {
            "<unk>", "<|begin_of_text|>", "<|end_of_text|>",
            "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|patch|>"
        };
        std::vector<int32_t> ttypes = {3, 3, 3, 3, 3, 3, 3, 3};
        constexpr uint32_t kEot = 6;
        for (int c = 32; c <= 126; ++c) {
            toks.push_back(gpt2_encode_ascii(std::string(1, char(c))));
            ttypes.push_back(1);
        }
        toks.push_back(gpt2_encode_ascii("\n"));
        ttypes.push_back(1);

        MiniGguf mg;
        mg.kv_str("general.architecture", "muse-glimmer");
        mg.kv_str("tokenizer.ggml.model", "gpt2");
        mg.kv_str("tokenizer.ggml.pre", "llama4");
        mg.kv_bool("tokenizer.ggml.ignore_merges", true);
        mg.kv_str_arr("tokenizer.ggml.tokens", toks);
        mg.kv_i32_arr("tokenizer.ggml.token_type", ttypes);
        mg.kv_str_arr("tokenizer.ggml.merges", {});
        mg.kv_u32("tokenizer.ggml.bos_token_id", 1u);
        mg.kv_u32("tokenizer.ggml.eos_token_id", 2u);
        mg.kv_u32("tokenizer.ggml.eot_token_id", kEot);
        mg.kv_bool("tokenizer.ggml.add_bos_token", false);
        const auto mp = dir / "muse_tok.gguf";
        mg.write(mp);
        tqllm::Tokenizer mtok;
        mtok.load(mp.string());

        auto & so = tqserve::serve_options();
        const auto saved_so = so;
        so.muse_channels = true;
        so.verbatim_effort = true;
        so.think_off_without_tools = true;
        so.think_open = " to=self<|message|>";
        so.think_close = "<|eom|><|start|>assistant to=user<|message|>";
        so.think_off = " to=user<|message|>";

        // F3(a): Small explicit thinking_budget=2 must NOT cut mid-header (" to=self"), must wait for <|message|> + body.
        const std::vector<uint32_t> tiny_gen = mtok.encode(
            " to=self<|message|>plan\n",
            tqllm::Tokenizer::Specials::all);
        const size_t open_hdr_len = mtok.encode(" to=self<|message|>", tqllm::Tokenizer::Specials::all).size();
        CHECK(open_hdr_len > 2u);
        CHECK(tqserve::muse_thinking_state(mtok, true, tiny_gen.data(), 2u) == tqserve::MuseThinkState::PendingHeader);
        CHECK(tqserve::muse_thinking_state(mtok, true, tiny_gen.data(), open_hdr_len) == tqserve::MuseThinkState::OpenBody);
        {
            tqserve::ChatRequest tr;
            tr.thinking = true;
            tr.prompt_text = "<|start|>user<|message|>hi<|eot|><|start|>assistant";
            tr.thinking_budget = 2;
            tr.max_tokens = 64;
            tr.continuation = 1;
            tqserve::ThinkingBudgetGuard tg(tr, true);
            CHECK(tqserve::check_thinking_budget(tg, mtok, tr, so, tiny_gen));
            CHECK(tg.tripped && tg.cut_at == static_cast<uint32_t>(open_hdr_len));
        }

        // F3(b): Multi-segment <|eom|><|start|>assistant to=self<|message|> landing right on budget must stay PendingHeader
        // (neither disarm nor cut mid-header), then cut on newline inside segment 2 OpenBody.
        const std::string seg1_eom = " to=self<|message|>step 1<|eom|>";
        const std::string seg2_hdr = "<|start|>assistant to=self<|message|>";
        const std::string seg2_line = "a_12=874707, S_10=108340\n";
        const std::vector<uint32_t> p1_raw = mtok.encode(seg1_eom + seg2_hdr + seg2_line + "extra",
                                                         tqllm::Tokenizer::Specials::all);
        const size_t eom_at = mtok.encode(seg1_eom, tqllm::Tokenizer::Specials::all).size();
        const size_t cut_len = mtok.encode(seg1_eom + seg2_hdr + seg2_line, tqllm::Tokenizer::Specials::all).size();
        CHECK(tqserve::muse_thinking_state(mtok, true, p1_raw.data(), eom_at) == tqserve::MuseThinkState::PendingHeader);
        CHECK(tqserve::muse_thinking_state(mtok, true, p1_raw.data(), cut_len) == tqserve::MuseThinkState::OpenBody);

        tqserve::ChatRequest mr;
        mr.thinking = true;
        mr.prompt_text = "<|start|>user<|message|>recurrence<|eot|><|start|>assistant";
        mr.thinking_budget = static_cast<int32_t>(eom_at);  // budget lands right on <|eom|> between segments!
        mr.budget_message = "\nBudget reached; state final results in 5 brief lines.";
        mr.auto_budget = true;
        mr.max_tokens = 256;
        mr.return_token_ids = true;
        mr.continuation = 1;
        {
            tqserve::ThinkingBudgetGuard mg_guard(mr, true);
            CHECK(tqserve::check_thinking_budget(mg_guard, mtok, mr, so, p1_raw));
            CHECK(mg_guard.tripped && mg_guard.cut_at == static_cast<uint32_t>(cut_len));
        }

        // F3(c): Trailing incomplete headerless segment (<|eom|><|start|>assistant to=self without <|message|>) never leaks into text.
        {
            const std::vector<uint32_t> partial_tail = mtok.encode(
                " to=self<|message|>step 1<|eom|><|start|>assistant to=self",
                tqllm::Tokenizer::Specials::all);
            tqserve::DecodeResult pr;
            tqserve::finish(mtok, mr, partial_tail, pr);
            CHECK(pr.text.empty() && pr.reasoning == "step 1");
        }

        tqserve::DecodeResult r1;
        r1.prompt_tokens = 490;
        r1.prefill_ms = 225.0;
        r1.decode_ms = 1000.0;
        tqserve::finish(mtok, mr, p1_raw, r1, static_cast<uint32_t>(cut_len));
        CHECK(r1.finish_reason == "length" && r1.think_opened && !r1.think_closed);
        CHECK(r1.raw_token_ids.size() == cut_len);

        const auto forced = tqserve::encode_budget_force_close(
            mtok,
            tqserve::muse_effective_budget_message(so, mr, false),
            tqserve::muse_effective_think_close(so, mr));
        auto mr2 = tqserve::make_budget_phase2(mr, {10u, 11u}, r1.raw_token_ids, forced, r1.completion_tokens);
        const std::vector<uint32_t> p2_gen = mtok.encode("FINAL_ANSWER: a_12=874707, S_10=108340<|eot|>",
                                                         tqllm::Tokenizer::Specials::all);
        tqserve::DecodeResult r2;
        r2.prompt_tokens = 490 + static_cast<uint32_t>(cut_len + forced.size());
        r2.cached_tokens = 490 + static_cast<uint32_t>(cut_len);
        r2.prefill_ms = 22.0;
        r2.decode_ms = 80.0;
        tqserve::finish(mtok, mr2, p2_gen, r2);
        CHECK(r2.finish_reason == "stop" && r2.text == "FINAL_ANSWER: a_12=874707, S_10=108340");

        // R1: /v1/completions (req.chat == false, raw prompt without <|message|>) preserves direct completion text.
        {
            tqserve::ChatRequest raw_req;
            raw_req.chat = false;
            raw_req.thinking = false;
            raw_req.prompt_text = "def f():";
            raw_req.max_tokens = 32;
            const std::vector<uint32_t> raw_gen = mtok.encode(" return 1<|eot|>", tqllm::Tokenizer::Specials::all);
            tqserve::DecodeResult raw_res;
            tqserve::finish(mtok, raw_req, raw_gen, raw_res);
            CHECK(raw_res.finish_reason == "stop" && raw_res.text == "return 1");
        }

        // R2: thinking_budget == 0 with req.tools == true injects tool-aware budget_message + open "<|eom|><|start|>assistant".
        {
            tqserve::ChatRequest b0_tool;
            b0_tool.chat = true;
            b0_tool.thinking = true;
            b0_tool.tools = true;
            b0_tool.prompt_text = "<|start|>user<|message|>weather<|eot|><|start|>assistant";
            b0_tool.max_tokens = 64;
            tqserve::resolve_thinking_budget(
                b0_tool, 0,
                tqserve::muse_effective_budget_message(so, b0_tool, false, "\nBudget reached; state final results in 5 brief lines."),
                512);
            CHECK(!b0_tool.thinking);
            CHECK(b0_tool.prompt_text.find("proceed directly to the tool call") != std::string::npos);
            CHECK(b0_tool.prompt_text.ends_with("<|eom|><|start|>assistant"));
        }

        const auto comb = tqserve::combine_budget_phases(
            mtok, mr, r1, r2, forced,
            [](const auto & tk, const auto & rq, const auto & ids, auto & res) { tqserve::finish(tk, rq, ids, res); });
        CHECK(comb.finish_reason == "stop" && comb.think_opened && comb.think_closed);
        CHECK(comb.prefill_ms == 225.0 && comb.decode_ms == 1102.0);
        CHECK(comb.reasoning.find("S_10=108340") != std::string::npos);
        CHECK(comb.reasoning.find("Budget reached") != std::string::npos);
        CHECK(comb.text == "FINAL_ANSWER: a_12=874707, S_10=108340");

        // F4: req.tools Phase-2 forced close leaves "<|eom|><|start|>assistant" open for tool channel emission.
        auto tmr = mr;
        tmr.tools = true;
        const auto tforced = tqserve::encode_budget_force_close(
            mtok,
            tqserve::muse_effective_budget_message(so, tmr, false),
            tqserve::muse_effective_think_close(so, tmr));
        const std::vector<uint32_t> tp2_gen = mtok.encode(
            " to=user<|message|>Tool result ready.<|eot|>",
            tqllm::Tokenizer::Specials::all);
        tqserve::DecodeResult tr2;
        tqserve::finish(mtok, tqserve::make_budget_phase2(tmr, {10u}, r1.raw_token_ids, tforced, r1.completion_tokens), tp2_gen, tr2);
        const auto tcomb = tqserve::combine_budget_phases(
            mtok, tmr, r1, tr2, tforced,
            [](const auto & tk, const auto & rq, const auto & ids, auto & res) { tqserve::finish(tk, rq, ids, res); });
        CHECK(tcomb.think_opened && tcomb.think_closed && tcomb.text == "Tool result ready.");
        CHECK(tcomb.reasoning.find("proceed directly to the tool call") != std::string::npos);
        so = saved_so;
    }

    std::filesystem::remove_all(dir);
    std::printf("nemochonk-tokenizer: PASS\n");
    return 0;
}
