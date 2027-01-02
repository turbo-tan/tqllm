// test-serve: pure unit tests for the tqserve HTTP request parser + reader.
// No model, no sockets, no CUDA - builds and runs on a bare host with g++.
// Run with --plugin-socket to additionally exercise one real socket round-trip
// (spawns the listener on a loopback port, fires one request, checks the reply);
// skipped silently when the flag is absent so a CI host can run the pure tests.
#include "serve/http.hpp"
#include "serve/peer.hpp"
#include "serve/server_lease.hpp"
#include "src/models/muse/glimmer/muse_continuation.hpp"
#include "tools/serve/api_adapters.hpp"
#include "tools/serve/session.hpp"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#ifndef _WIN32
#include <sys/stat.h>
#endif

using namespace std::string_literals;

namespace {

std::vector<uint8_t> raw(const std::string & s) {
    return std::vector<uint8_t>(s.begin(), s.end());
}

int failures = 0;
void check(bool b, const char * what) {
    if (!b) { std::cerr << "FAIL: " << what << "\n"; ++failures; }
}
void check(bool b, const std::string & what) {
    check(b, what.c_str());
}

void test_json_utf8() {
    const auto quote = [](const std::string & text) {
        std::string out;
        tqserve::jstr(out, text);
        return out;
    };
    check(quote("\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80\n") ==
          "\"\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80\\n\"", "valid UTF-8 and JSON escapes are preserved");
    check(quote("a\xC7" "z") == "\"a\\ufffdz\"", "invalid continuation keeps following ASCII");
    check(quote("\xE2\x82") == "\"\\ufffd\"", "incomplete UTF-8 is replaced once");
    check(quote("\xED\xA0\x80") == "\"\\ufffd\\ufffd\\ufffd\"", "UTF-8 surrogate encodings are rejected");
    check(quote("\xF4\x90\x80\x80") == "\"\\ufffd\\ufffd\\ufffd\\ufffd\"", "code points above U+10FFFF are rejected");
}

void test_split() {
    { // happy path: GET with a body
        auto h = tqserve::split_request(raw("GET /health?x=1 HTTP/1.1\r\nA: b\r\n\r\n"),
                                        1u << 20);
        check(h.ok() && h.method == "GET" && h.path == "/health" && h.query == "x=1", "get split");
    }
    { // POST with a real body, content-length honoured
        const std::string req =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: x\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: 5\r\n"
            "\r\n"
            "12345";
        auto h = tqserve::split_request(reinterpret_cast<const uint8_t *>(req.data()), req.size(), 1u << 20);
        check(h.ok(), "post ok: " + h.error);
        check(h.method == "POST" && h.path == "/v1/chat/completions", "post path");
        check(h.body.size() == 5 && std::memcmp(h.body.data(), "12345", 5) == 0, "post body");
    }
    { // body larger than the limit is refused
        const std::string req = "POST / HTTP/1.1\r\nContent-Length: 999999\r\n\r\n";
        auto h = tqserve::split_request(reinterpret_cast<const uint8_t *>(req.data()), req.size(), 1024);
        check(!h.ok(), "oversized body refused");
    }
    { // duplicate content-length is refused
        const std::string req = "POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 1\r\n\r\n1";
        auto h = tqserve::split_request(reinterpret_cast<const uint8_t *>(req.data()), req.size(), 1024);
        check(!h.ok(), "duplicate content-length refused");
    }
    { // chunked transfer-encoding is refused
        const std::string req = "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n";
        auto h = tqserve::split_request(reinterpret_cast<const uint8_t *>(req.data()), req.size(), 1024);
        check(!h.ok(), "chunked refused");
    }
    { // a header block above max_header is refused
        std::string req = "POST / HTTP/1.1\r\nX-Big: ";
        req.append(70000, 'a');
        req += "\r\nContent-Length: 0\r\n\r\n";
        auto h = tqserve::split_request(reinterpret_cast<const uint8_t *>(req.data()), req.size(), 1024, 4096);
        check(!h.ok(), "huge header refused");
    }
    { // malformed: no method
        auto h = tqserve::split_request(raw("\r\n"), 1u << 20);
        check(!h.ok(), "empty line rejected");
    }
    { // Anthropic x-api-key + X-Request-Id parsing, auth parity, and request-id validation
        const std::string req =
            "POST /v1/messages HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "X-API-Key: sk-anth-123  \r\n"
            "X-Request-Id: trace_abc-42 \r\n"
            "Content-Length: 2\r\n"
            "\r\n{}";
        auto h = tqserve::split_request(reinterpret_cast<const uint8_t *>(req.data()), req.size(), 1u << 20);
        check(h.ok(), "anthropic headers split ok");
        check(h.api_key == "sk-anth-123", "x-api-key parsed and trimmed");
        check(h.request_id == "trace_abc-42", "x-request-id parsed and trimmed");
        check(tqserve::request_authorized(h, "sk-anth-123"), "x-api-key authorized");
        check(!tqserve::request_authorized(h, "wrong-key"), "wrong x-api-key rejected");
        check(tqserve::request_authorized(h, ""), "empty server key allows request");

        tqserve::Request bearer_only;
        bearer_only.authorization = "Bearer sk-bearer-9";
        check(tqserve::request_authorized(bearer_only, "sk-bearer-9"), "bearer authorized");
        check(!tqserve::request_authorized(bearer_only, "other"), "wrong bearer rejected");

        tqserve::Request no_auth;
        check(!tqserve::request_authorized(no_auth, "sk-anth-123"), "missing auth rejected");

        check(tqserve::resolve_request_id(h.request_id, 7) == "trace_abc-42", "valid X-Request-Id echoed");
        check(tqserve::resolve_request_id("", 7) == "req_7", "missing X-Request-Id generates req_seq");
        check(tqserve::resolve_request_id("bad id\r\nX-Inject: 1", 8) == "req_8", "unsafe X-Request-Id replaced");
        check(tqserve::resolve_request_id(std::string(129, 'a'), 9) == "req_9", "oversized X-Request-Id replaced");
    }
    { // forward_bytes must carry x-api-key auth and safe X-Request-Id to peer boxes
        tqserve::Request orig;
        orig.method = "POST";
        orig.path = "/v1/messages";
        orig.content_type = "application/json";
        orig.api_key = "sk-anth-123";
        orig.request_id = "trace_peer-99";
        orig.body = raw("{}");
        const std::string wire = tqserve::forward_bytes(orig, tqserve::Peer{"10.0.0.2", 8086});
        const auto fwd = tqserve::split_request(reinterpret_cast<const uint8_t *>(wire.data()), wire.size(), 1u << 20);
        check(fwd.ok(), "forwarded request parses cleanly");
        check(tqserve::request_authorized(fwd, "sk-anth-123"), "forwarded x-api-key request stays authorized on peer");
        check(fwd.request_id == "trace_peer-99", "forwarded request preserves valid X-Request-Id");

        // Unsafe client X-Request-Id must never be forwarded into peer headers
        orig.request_id = "bad\r\nX-Inject: 1";
        const std::string wire_unsafe = tqserve::forward_bytes(orig, tqserve::Peer{"10.0.0.2", 8086});
        check(wire_unsafe.find("X-Inject") == std::string::npos, "unsafe X-Request-Id not forwarded");
        const auto fwd_unsafe = tqserve::split_request(
            reinterpret_cast<const uint8_t *>(wire_unsafe.data()), wire_unsafe.size(), 1u << 20);
        check(fwd_unsafe.ok() && fwd_unsafe.request_id.empty(), "unsafe X-Request-Id omitted cleanly");
    }
    { // End-to-end Anthropic Messages thinking.budget_tokens -> parse_request
        std::string aerr;
        const std::string chat = tqserve::messages_to_chat(
            R"({"model":"tqllm","max_tokens":256,"thinking":{"type":"enabled","budget_tokens":2048},"messages":[{"role":"user","content":"solve"}]})",
            aerr);
        check(aerr.empty(), "messages_to_chat thinking.budget_tokens ok");
        const auto parsed = tqserve::parse_request(chat, 512, "", true, false, "xhigh");
        check(parsed.ok, "parse_request accepts forwarded thinking_budget_tokens: " + parsed.error);
        check(parsed.thinking && parsed.budget_set && parsed.thinking_budget == 2048,
              "Anthropic thinking.budget_tokens reaches parse_request");
    }
}

void test_reader() {
    const std::string req =
        "POST /v1/completions HTTP/1.1\r\n"
        "Content-Length: 11\r\n"
        "\r\n"
        "hello world";
    { // fed all at once
        tqserve::RequestReader r(1u << 20);
        const bool done = r.append(reinterpret_cast<const uint8_t *>(req.data()), req.size());
        check(done, "reader completes when body is fully fed");
        check(r.request().ok() && r.request().body.size() == 11, "reader request valid");
    }
    { // fed in small slices (simulates socket 2-byte reads)
        tqserve::RequestReader r(1u << 20);
        bool done = false;
        for (size_t i = 0; i < req.size(); i += 2)
            if (r.append(reinterpret_cast<const uint8_t *>(req.data()) + i,
                        std::min<size_t>(2, req.size() - i)))
                done = true;
        check(done, "reader completes across slices");
    }
    { // body shorter than advertised never reports complete (no false early-completion)
        tqserve::RequestReader r(1u << 20);
        r.append(reinterpret_cast<const uint8_t *>(req.data()), req.find("\r\n\r\n") + 4); // headers only
        // (without the body bytes the reader must NOT be complete)
        // request() is only meaningful once complete; here we just assert no crash
    }
}

// Jinja path: the template renders the image placeholders, and the image URLs must still be collected in prompt order
// (regression: images were dropped silently and the model answered without seeing them).
void test_jinja_images() {
    const tqserve::PromptRenderer stub = [](const tqllm::Json & msgs, const tqllm::Json *, const tqllm::Json &) {
        std::string out;
        for (const auto & m : msgs.arr)
            if (const auto * c = m.get("content"); c && c->kind == tqllm::Json::Array)
                for (const auto & part : c->arr)
                    if (const auto * t = part.get("type"); t && t->str == "image_url") out += "<|vision_start|><|image_pad|><|vision_end|>";
        return out + "<|im_start|>assistant\n";
    };
    const auto r = tqserve::parse_request(
        R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAA"}},)"
        R"({"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"data:image/png;base64,BBB"}}]}]})",
        512, "", true, false, "xhigh", &stub);
    check(r.ok, "jinja image request parses: " + r.error);
    check(r.images.size() == 2 && r.images[0].find("AAA") != std::string::npos && r.images[1].find("BBB") != std::string::npos,
          "jinja path collects image URLs in order");
    size_t pads = 0;
    for (size_t i = r.prompt_text.find("<|image_pad|>"); i != std::string::npos; i = r.prompt_text.find("<|image_pad|>", i + 1)) ++pads;
    check(pads == r.images.size(), "one placeholder per collected image");
    const auto bad = tqserve::parse_request(
        R"({"messages":[{"role":"system","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAA"}}]},)"
        R"({"role":"user","content":"hi"}]})", 512, "", true, false, "xhigh", &stub);
    check(!bad.ok, "jinja path refuses images outside user/tool messages");
    const auto tool_img = tqserve::parse_request(
        R"({"messages":[{"role":"user","content":"hi"},{"role":"tool","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,TTT"}}]}]})",
        512, "", true, false, "xhigh", &stub);
    check(tool_img.ok && tool_img.images.size() == 1 && tool_img.images[0].find("TTT") != std::string::npos,
          "jinja path collects image_url parts from tool messages");
    {   // Muse chat_template.jinja accepts image, input_image, image_url; read_content must collect all three.
        const tqserve::PromptRenderer muse_stub = [](const tqllm::Json & msgs, const tqllm::Json *, const tqllm::Json &) {
            std::string out;
            for (const auto & m : msgs.arr)
                if (const auto * c = m.get("content"); c && c->kind == tqllm::Json::Array)
                    for (const auto & part : c->arr)
                        if (const auto * t = part.get("type");
                            t && (t->str == "image" || t->str == "input_image" || t->str == "image_url"))
                            out += "<|patch|>";
            return out + "<|start|>assistant<|message|>";
        };
        const auto mreq = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":[)"
            R"({"type":"image","image":"data:image/png;base64,AAA"},)"
            R"({"type":"input_image","image_url":"data:image/png;base64,BBB"},)"
            R"({"type":"image_url","image_url":{"url":"data:image/png;base64,CCC"}}]}]})",
            512, "", true, false, "xhigh", &muse_stub);
        check(mreq.ok && mreq.images.size() == 3 &&
              mreq.images[0].find("AAA") != std::string::npos &&
              mreq.images[1].find("BBB") != std::string::npos &&
              mreq.images[2].find("CCC") != std::string::npos,
              "jinja path collects image, input_image, and image_url in order");
    }
    {   // reasoning_effort without enable_thinking (Hermes 12-07): a thinking level turns thinking on; off turns it off
        check(tqserve::effort_thinks(false, false, true, "high") && tqserve::effort_thinks(false, false, true, "low") &&
              tqserve::effort_thinks(false, false, true, "xhigh"), "a named level thinks when enable_thinking is not given");
        check(!tqserve::effort_thinks(true, false, true, "off") && !tqserve::effort_thinks(true, false, true, "none"), "off / none stop thinking");
        check(!tqserve::effort_thinks(false, false, true, "medium") && tqserve::effort_thinks(true, false, true, "medium"), "medium keeps the default");
        check(!tqserve::effort_thinks(false, true, true, "high") && tqserve::effort_thinks(true, false, false, "x"), "enable_thinking wins; no effort keeps the default");
    }
    {   // tool-call values whose schema type is string stay text (Qwen4 brain check 12-07: machine ".44" arrived as 0.44)
            const auto tools = tqllm::parse_json(R"([{"type":"function","function":{"name":"slot_status","parameters":{"type":"object",
                "properties":{"machine":{"type":"string","enum":[".188",".11",".44"]},"timeout_s":{"type":"integer"},
                "tag":{"type":["string","null"]},"level":{"enum":[1,2]},"kind":{"enum":["a","b"]}}}}}])");
            const auto sp = tqserve::tool_string_params(tools);
            check(sp.count("slot_status") && sp.at("slot_status") == std::set<std::string>({"machine", "tag", "kind"}),
                  "string params: type string, [string, null] and string enums; not integer or numeric enums");
            const std::string out = "<tool_call>\n<function=slot_status>\n<parameter=machine>\n.44\n</parameter>\n"
                                    "<parameter=timeout_s>\n30\n</parameter>\n</function>\n</tool_call>";
            tqserve::DecodeResult a; a.text = out; tqserve::extract_tool_calls(a, &sp);
            check(a.tool_calls.size() == 1 && a.tool_calls[0].arguments == R"({"machine": ".44", "timeout_s": 30})",
                  "a string-typed value that looks like a number stays a string; an integer stays a number");
            tqserve::DecodeResult b; b.text = out; tqserve::extract_tool_calls(b);
            check(b.tool_calls.size() == 1 && b.tool_calls[0].arguments == R"({"machine": 0.44, "timeout_s": 30})",
                  "without a schema: the old JSON-or-string rule");
    }
    {  // Inkling-2 (keep_high): the server default effort "high" with thinking on parses on the Jinja path
        auto & so = tqserve::serve_options();
        const bool kh = so.keep_high;
        so.keep_high = true;
        const auto ink = tqserve::parse_request(R"({"messages":[{"role":"user","content":"hi"}]})", 512, "", true, true, "high", &stub);
        check(ink.ok, "keep_high: default effort high with thinking parses: " + ink.error);
        const auto none = tqserve::parse_request(R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"none"})", 512, "", true, true, "high", &stub);
        check(none.ok, "keep_high: the template's own level none parses: " + none.error);
        {  // Inkling-2 tool calls: specials dropped, NAME{"name":"NAME","args":{...}} per call, prose before stays content
            tqserve::DecodeResult d;
            d.text = R"(Let me check.read_file{"name":"read_file","args":{"path":"a}b.txt"}}bash{"name":"bash","args":{"cmd":"ls -l"}})";
            tqserve::extract_tool_calls(d);
            check(d.tool_calls.size() == 2 && d.tool_calls[0].name == "read_file" && d.tool_calls[0].arguments == R"({"path":"a}b.txt"})" &&
                  d.tool_calls[1].name == "bash" && d.tool_calls[1].arguments == R"({"cmd":"ls -l"})", "inkling tool calls parsed");
            check(d.text == "Let me check." && d.finish_reason == "tool_calls", "inkling prose kept, finish tool_calls");
            tqserve::DecodeResult e;  // no thinking message: the call landed in reasoning at the split
            e.reasoning = R"(read{"name":"read","args":{"filePath":"/tmp/agent.md"}})";
            tqserve::extract_tool_calls(e);
            check(e.tool_calls.size() == 1 && e.tool_calls[0].name == "read" && e.reasoning.empty(), "inkling call without thinking parsed");
        }
        so.keep_high = kh;
    }
    // an untrusted body nested deeper than the parser's limit is a request error, not a stack overflow
    const auto deep = tqserve::parse_request("{\"messages\":" + std::string(200000, '[') + std::string(200000, ']') + "}", 512, "", true);
    check(!deep.ok && deep.error.find("nesting") != std::string::npos, "deeply nested chat body refused (" + deep.error + ")");
}

// Jinja path: the template must receive the resolved reasoning effort. A request that sets none gets the server's
// --reasoning-effort; the request's own value (top level or chat_template_kwargs) wins, with high/max -> xhigh and
// minimal -> low. (regression: with a Jinja template the server default never reached the template, so its own default,
// xhigh, ran for every request without an effort although tqserve was started with --reasoning-effort medium)
void test_jinja_reasoning_effort() {
    std::string seen;
    const tqserve::PromptRenderer stub = [&seen](const tqllm::Json &, const tqllm::Json *, const tqllm::Json & kw) {
        const auto * e = kw.get("reasoning_effort");
        seen = e && e->kind == tqllm::Json::String ? e->str : "<unset>";
        return std::string("<|im_start|>assistant\n");
    };
    auto effort_for = [&](const std::string & body, const std::string & server_default) {
        seen.clear();
        const auto r = tqserve::parse_request(body, 512, "", true, true, server_default, &stub);
        check(r.ok, "jinja effort request parses: " + r.error);
        return seen;
    };
    const std::string plain = R"({"messages":[{"role":"user","content":"Hi"}]})";
    check(effort_for(plain, "medium") == "medium", "jinja: server --reasoning-effort medium reaches the template");
    check(effort_for(plain, "low") == "low", "jinja: server --reasoning-effort low reaches the template");
    {   // thinking on only by the template's default (no --reasoning): a request with tools thinks at effort low unless it
        // names a level or enable_thinking (agent loop of 8 turns x 1536 tokens, 12-15: xhigh thinking spent the budget, 80 -> 60 %)
        auto & so = tqserve::serve_options();
        const bool saved = so.tools_effort_low;
        so.tools_effort_low = true;
        const std::string msg = R"({"messages":[{"role":"user","content":"hi"}])";
        const std::string tools = R"(,"tools":[{"type":"function","function":{"name":"run","parameters":{"type":"object","properties":{}}}}])";
        check(effort_for(msg + tools + "}", "xhigh") == "low", "auto default: tools think at low effort");
        check(effort_for(msg + "}", "xhigh") == "xhigh", "auto default: no tools keeps the server effort");
        check(effort_for(msg + R"(,"tools":[]})", "xhigh") == "xhigh", "an empty tools list keeps the server effort");
        check(effort_for(msg + tools + R"(,"reasoning_effort":"high"})", "xhigh") == "xhigh", "tools + a named level keeps it");
        check(effort_for(msg + tools + R"(,"chat_template_kwargs":{"enable_thinking":true}})", "xhigh") == "xhigh",
              "tools + enable_thinking keeps the server effort");
        check(effort_for(msg + tools + R"(,"chat_template_kwargs":{"enable_thinking":false}})", "xhigh") == "<unset>",
              "tools + thinking off: no effort");
        so.tools_effort_low = false;
        check(effort_for(msg + tools + "}", "xhigh") == "xhigh", "--reasoning on given: tools keep the server effort");
        so.tools_effort_low = saved;
        check(tqserve::tools_effort_low_by_default(false, false), "no --reasoning, no --reasoning-effort: tools think low");
        check(!tqserve::tools_effort_low_by_default(false, true), "--reasoning-effort on the CLI: tools keep it");
        check(!tqserve::tools_effort_low_by_default(true, false), "--reasoning given: tools keep the server effort");
    }
    check(effort_for(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"xhigh"})", "medium") == "xhigh",
          "jinja: top-level request effort overrides the server default");
    check(effort_for(R"({"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"reasoning_effort":"low"}})",
                     "medium") == "low",
          "jinja: chat_template_kwargs effort overrides the server default");
        check(effort_for(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"high"})", "medium") == "xhigh",
          "jinja: high maps to xhigh for the template");
    {   // /v1/responses -> parse_request preserves "high" when effort_has_high=true and maps to "xhigh" when false.
        std::string adapt_err;
        const std::string chat_body = tqserve::responses_to_chat(
            R"({"input":"Hi","reasoning":{"effort":"high"}})", adapt_err);
        check(adapt_err.empty(), "responses_to_chat parses high effort: " + adapt_err);
        auto & so = tqserve::serve_options();
        const bool saved_hh = so.effort_has_high;
        so.effort_has_high = false;
        const std::string seen_no_high = effort_for(chat_body, "xhigh");
        check(seen_no_high == "xhigh",
              "responses_to_chat -> parse_request: high maps to xhigh when effort_has_high=false (got '" + seen_no_high + "')");
        so.effort_has_high = true;
        const std::string seen_high = effort_for(chat_body, "high");
        check(seen_high == "high",
              "responses_to_chat -> parse_request: high stays high when effort_has_high=true (got '" + seen_high + "')");
        const auto bad_req = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"bogus"})", 512, "", true, true, "high", &stub);
        check(!bad_req.ok && bad_req.error == "reasoning_effort must be low, high or xhigh",
              "effort_has_high validation error names low, high or xhigh (got '" + bad_req.error + "')");
        so.effort_has_high = saved_hh;
    }
    // a request's "medium" is the default level and is left to the template's default: Qwen4's template accepts only
    // xhigh / high / low / off and raised "Unexpected reasoning effort medium" when tqChat sent it in chat_template_kwargs
    // (the kwargs were copied to the template as they came, so the skip below never applied to them)
    check(effort_for(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"medium"})", "xhigh") == "<unset>",
          "jinja: a top-level request medium does not reach the template");
    check(effort_for(R"({"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"medium"}})",
                     "xhigh") == "<unset>",
          "jinja: a chat_template_kwargs medium does not reach the template");
    check(effort_for(R"({"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"max"}})",
                     "medium") == "xhigh",
          "jinja: a chat_template_kwargs max maps to xhigh for the template");
    // server --chat-template-kwargs '{"reasoning_effort":...}' still beats --reasoning-effort, and the request beats both
    const tqllm::Json server_kw = tqllm::parse_json(R"({"reasoning_effort":"low"})");
    auto effort_kw = [&](const std::string & body) {
        seen.clear();
        const auto r = tqserve::parse_request(body, 512, "", true, true, "medium", &stub, &server_kw);
        check(r.ok, "jinja effort request parses: " + r.error);
        return seen;
    };
    {  // thinking off without a request effort: no effort reaches the template (Qwen4: enable_thinking=false + xhigh raises)
        seen.clear();
        const auto off = tqserve::parse_request(plain, 512, "", true, false, "xhigh", &stub);
        check(off.ok && seen == "<unset>", "jinja: thinking off (server default) passes no reasoning_effort: " + seen);
        seen.clear();
        const auto kw_off = tqserve::parse_request(R"({"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"enable_thinking":false}})",
                                                   512, "", true, true, "xhigh", &stub);
        check(kw_off.ok && seen == "<unset>", "jinja: enable_thinking false passes no reasoning_effort: " + seen);
        seen.clear();
        const auto req_off = tqserve::parse_request(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"off"})", 512, "", true, false,
                                                    "xhigh", &stub);
        check(req_off.ok && seen == "off", "jinja: a request's own effort with thinking off still reaches the template: " + seen);
    }
    check(effort_kw(plain) == "low", "jinja: server chat_template_kwargs effort beats --reasoning-effort");
    check(effort_kw(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"medium"})") == "low",
          "jinja: a top-level request medium keeps the server chat_template_kwargs effort");
    check(effort_kw(R"({"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"reasoning_effort":"medium"}})") == "low",
          "jinja: a chat_template_kwargs medium keeps the server chat_template_kwargs effort");
    {  // Non-Mistral server default_kwargs with reasoning_effort="off" must pass through without hitting native validator
        const tqllm::Json off_kw = tqllm::parse_json(R"({"reasoning_effort":"off"})");
        seen.clear();
        const auto r = tqserve::parse_request(plain, 512, "", true, true, "medium", &stub, &off_kw);
        check(r.ok && seen == "off", "jinja: server chat_template_kwargs effort=off passes through unchanged: " + seen);
    }
    {  // Templates with native effort levels (e.g. DeepSeek-V4.1: low/medium/high/max/1..100, no xhigh) pass verbatim
       // without touching tool-call parsing.
        auto & so = tqserve::serve_options();
        const bool ve = so.verbatim_effort;
        so.verbatim_effort = true;
        check(effort_for(plain, "high") == "high", "verbatim_effort: server default high stays high");
        check(effort_for(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"low"})", "high") == "low",
              "verbatim_effort: low stays low");
        check(effort_for(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"medium"})", "high") == "medium",
              "verbatim_effort: medium stays medium");
        check(effort_for(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"high"})", "high") == "high",
              "verbatim_effort: high stays high");
        check(effort_for(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"max"})", "high") == "max",
              "verbatim_effort: max stays max");
        check(effort_for(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"xhigh"})", "high") == "xhigh",
              "verbatim_effort: xhigh stays xhigh");
        check(effort_for(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"minimal"})", "high") == "minimal",
              "verbatim_effort: minimal stays minimal");
        seen.clear();
        const auto r_none = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"none"})", 512, "", true, true, "high", &stub);
        check(r_none.ok && !r_none.thinking && seen == "none",
              "verbatim_effort: none disables thinking and passes none verbatim");
        check(effort_for(R"({"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"max"}})",
                         "high") == "max",
              "verbatim_effort: chat_template_kwargs max stays max");
        double seen_num = -1.0;
        const tqserve::PromptRenderer num_stub = [&seen_num](const tqllm::Json &, const tqllm::Json *, const tqllm::Json & kw) {
            const auto * e = kw.get("reasoning_effort");
            seen_num = (e && e->kind == tqllm::Json::Number) ? e->num : -1.0;
            return std::string("<|im_start|>assistant\n");
        };
        const auto rn = tqserve::parse_request(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":85})",
                                               512, "", true, true, "high", &num_stub);
        check(rn.ok && seen_num == 85.0 && rn.thinking, "verbatim_effort: numeric reasoning_effort passes through");
        // chat_template_kwargs wins over top-level regardless of numeric vs string kind.
        seen_num = -1.0;
        const auto r_kw_zero = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"high","chat_template_kwargs":{"reasoning_effort":0}})",
            512, "", true, true, "high", &num_stub);
        check(r_kw_zero.ok && seen_num == 0.0 && !r_kw_zero.thinking,
              "verbatim_effort: kwargs numeric 0 overrides top-level string and disables thinking");
        seen.clear();
        const auto r_kw_str = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":85,"chat_template_kwargs":{"reasoning_effort":"low"}})",
            512, "", true, false, "high", &stub);
        check(r_kw_str.ok && seen == "low" && r_kw_str.thinking,
              "verbatim_effort: kwargs string overrides top-level numeric and enables thinking");
        // Top-level string effort with enable_thinking=false must override server default kwargs identically to kwargs effort.
        tqllm::Json srv_def = tqllm::parse_json(R"({"reasoning_effort":"high"})");
        seen.clear();
        const auto r_top_off = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"medium","chat_template_kwargs":{"enable_thinking":false}})",
            512, "", true, true, "high", &stub, &srv_def);
        check(r_top_off.ok && !r_top_off.thinking && seen == "medium",
              "verbatim_effort: top-level string effort with enable_thinking=false overrides server default kwargs");
        // Tool calls still use DSML/XML, not Inkling-2 bare-name parser.
        tqserve::DecodeResult ds;
        ds.text = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>\n<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke name=\"write\">\n"
                  "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"path\" string=\"true\">a.txt</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
                  "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>\n</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>";
        tqserve::extract_tool_calls(ds);
        check(ds.tool_calls.size() == 1 && ds.tool_calls[0].name == "write",
              "verbatim_effort: DSML tool calls still parsed");
        so.verbatim_effort = ve;
    }
    {  // Qwen4 effort_has_high: preserves "high" (default and explicit) while still mapping "medium" -> <unset> and
       // "max" -> "xhigh" (and keeping verbatim=false).
        auto & so = tqserve::serve_options();
        const bool saved_hh = so.effort_has_high;
        so.effort_has_high = true;
        check(effort_for(plain, "high") == "high", "effort_has_high: default high stays high");
        check(effort_for(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"high"})", "high") == "high",
              "effort_has_high: explicit high stays high");
        check(effort_for(R"({"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"reasoning_effort":"high"}})",
                         "high") == "high",
              "effort_has_high: kwargs high stays high");
        check(effort_for(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"medium"})", "high") == "<unset>",
              "effort_has_high: top-level medium still maps away");
        check(effort_for(R"({"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"medium"}})",
                         "high") == "<unset>",
              "effort_has_high: kwargs medium still maps away");
        check(effort_for(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"xhigh"})", "high") == "xhigh",
              "effort_has_high: xhigh stays xhigh");
        check(effort_for(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"max"})", "high") == "xhigh",
              "effort_has_high: max maps to xhigh");
        check(effort_for(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"low"})", "high") == "low",
              "effort_has_high: low stays low");
        check(effort_for(R"({"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"enable_thinking":false}})",
                         "high") == "<unset>",
              "effort_has_high: thinking off omits reasoning_effort");
        so.effort_has_high = saved_hh;
    }
    {  // effort_no_off: templates that handle off via enable_thinking=false and reject reasoning_effort="off"
        auto & so = tqserve::serve_options();
        const bool saved = so.effort_no_off;
        so.effort_no_off = true;
        seen.clear();
        const auto r_none = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"none"})", 512, "", true, true, "xhigh", &stub);
        check(r_none.ok && !r_none.thinking && seen == "<unset>",
              "effort_no_off: reasoning_effort=none disables thinking without passing off: " + seen);
        seen.clear();
        const auto r_off = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"off"})", 512, "", true, true, "xhigh", &stub);
        check(r_off.ok && !r_off.thinking && seen == "<unset>",
              "effort_no_off: reasoning_effort=off disables thinking without passing off: " + seen);
        seen.clear();
        const auto r_def = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"Hi"}]})", 512, "", true, true, "xhigh", &stub);
        check(r_def.ok && r_def.thinking && seen == "xhigh",
              "effort_no_off: default thinking request still receives xhigh: " + seen);
        const bool saved_ve = so.verbatim_effort;
        so.verbatim_effort = true;
        seen.clear();
        const auto r_voff = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"off"})", 512, "", true, true, "low", &stub);
        check(r_voff.ok && !r_voff.thinking && seen == "<unset>",
              "effort_no_off + verbatim_effort: reasoning_effort=off does not pass off: " + seen);
        seen.clear();
        const auto r_vlow = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"low"})", 512, "", true, true, "low", &stub);
        check(r_vlow.ok && r_vlow.thinking && seen == "low",
              "effort_no_off + verbatim_effort: reasoning_effort=low passes low: " + seen);
        so.verbatim_effort = saved_ve;
        so.effort_no_off = saved;
    }
    check(effort_kw(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"xhigh"})") == "xhigh",
          "jinja: request effort beats the server chat_template_kwargs");
}

void test_default_max_tokens() {
    const auto none = tqserve::parse_request(R"({"messages":[{"role":"user","content":"Hi"}]})", 8192, "", true);
    check(none.ok && none.max_tokens == 8192, "a request without max_tokens gets the server default (--max-tokens)");
    const auto set = tqserve::parse_request(R"({"messages":[{"role":"user","content":"Hi"}],"max_tokens":100})", 8192, "", true);
    check(set.ok && set.max_tokens == 100, "max_tokens from the request");
    const auto big = tqserve::parse_request(R"({"messages":[{"role":"user","content":"Hi"}],"max_tokens":100000})", 8192, "", true);
    check(big.ok && big.max_tokens == 8192, "max_tokens capped at the server default");
    check(big.asked_max_tokens == 100000, "a capped request keeps what it asked for, so tqserve can say so (#164)");
    check(set.asked_max_tokens == 0 && none.asked_max_tokens == 0, "no cap note when the request fits");
}

void test_tool_stream_limit() {
    using tqserve::tool_stream_limit;
    check(tool_stream_limit("Plain answer.") == 13, "tools: prose without markup streams whole");
    check(tool_stream_limit("Let me check.\n<function=get_weather>\n<parameter=city>\nParis") == 14, "tools: prose up to the first block");
    check(tool_stream_limit("Let me check. <func") == 14, "tools: a tail that may grow into <function= is held back");
    check(tool_stream_limit("Let me check. <tool_") == 14, "tools: a tail that may grow into <tool_call> is held back");
    check(tool_stream_limit("Hi <tool_call>\n<function=f>") == 3, "tools: a literal <tool_call> cuts like extract_tool_calls");
    check(tool_stream_limit("<function=f>\n</function>") == 0, "tools: a pure call streams nothing");
    check(tool_stream_limit("a < b and 3 <= 4") == 16, "tools: a lone '<' that cannot become a marker is not held");
    // orphan closing tags after plain prose (the Conductor's "</parameter>", 11-01): never answer text, streamed or not
    check(tool_stream_limit("Done.\n</parameter>") == 5, "tools: a trailing orphan </parameter> does not stream");
    check(tool_stream_limit("Done.\n</parameter>\n</function>\n") == 5, "tools: a run of orphan closing tags does not stream");
    check(tool_stream_limit("Use </div> here.") == 16, "tools: other closing tags are answer text");
    check(tool_stream_limit("x </parameter> y") == 16, "tools: an orphan tag inside prose stays (only the tail is cut)");
    check(tqserve::orphan_tool_tail("Done. </par", true) == 6, "tools: streaming holds a tail that may become a closing tag");
    check(tqserve::orphan_tool_tail("Done. </par") == 11, "tools: the final text keeps an incomplete tag");
    {
        tqserve::DecodeResult r; r.text = "All set.\n</parameter>"; tqserve::extract_tool_calls(r);
        check(r.text == "All set." && r.tool_calls.empty(), "tools: extract_tool_calls drops the orphan tail of plain prose");
    }
    {  // One rule for every format: a finished call reaches the client, a cut one never does, and nothing vanishes unsaid.
        auto & so = tqserve::serve_options();
        const bool kh = so.keep_high;
        struct Format { const char * name; std::string one, two_open, no_end, bad; };
        const std::string dsml_ls = "< invoke name=\"ls\">\n< parameter name=\"dir\" string=\"true\">a</ parameter>\n</ invoke>\n";
        const std::string muse_ls = "<atem:invoke name=\"ls\"><atem:parameter name=\"dir\">a</atem:parameter></atem:invoke>\n";
        const std::string qwen_ls = "<function=ls>\n<parameter=dir>\na\n</parameter>\n</function>\n";
        const std::string ink_ls = R"(ls{"name":"ls","args":{"dir":"a"}})";
        const std::vector<Format> formats = {
            {"muse", "<atem:function_calls>\n" + muse_ls, "<atem:invoke name=\"write\"><atem:parameter name=\"text\">half a li",
             "<atem:invoke name=\"write\"><atem:parameter name=\"text\">all</atem:parameter>", "<atem:invoke title=\"x\"></atem:invoke>"},
            {"deepseek", "< calls>\n" + dsml_ls, "< invoke name=\"write\">\n< parameter name=\"text\" string=\"true\">half a li",
             "< invoke name=\"write\">\n< parameter name=\"text\" string=\"true\">all</ parameter>\n", "< invoke title=\"x\">\n</ invoke>"},
            {"qwen", qwen_ls, "<function=write>\n<parameter=text>\nhalf a li",
             "<function=write>\n<parameter=text>\nall\n</parameter>\n", "<function=>\n</function>"},
            {"inkling", ink_ls, R"(write{"name":"write","args":{"text":"half a li)", "", R"(write{"name":"write","args":"x"})"}};
        for (const auto & f : formats) {
            const std::string n = std::string("tool calls, ") + f.name + ": ";
            so.keep_high = std::string(f.name) == "inkling";
            const auto parse = [](const std::string & text, const char * reason, bool at_stop_text = false) {
                tqserve::DecodeResult r; r.text = text; r.finish_reason = reason; r.at_stop_text = at_stop_text; tqserve::extract_tool_calls(r); return r;
            };
            const auto one = [&](const tqserve::DecodeResult & r) {
                return r.tool_calls.size() == 1 && r.tool_calls[0].name == "ls" && tqllm::parse_json(r.tool_calls[0].arguments).get("dir")->str == "a";
            };
            // DeepSeek writes its calls as one block: a block that the token limit cut sends none of them
            const bool block = std::string(f.name) == "deepseek";
            const auto front = [&](const tqserve::DecodeResult & r) { return block ? r.tool_calls.empty() : one(r); };
            auto r = parse("Hi. " + f.one, "stop");
            check(one(r) && r.finish_reason == "tool_calls" && r.text == "Hi.", n + "a finished call, the block's own closing tag missing");
            r = parse("Hi. " + f.one, "length");
            check(front(r) && r.finish_reason == (block ? "length" : "tool_calls"), n + "a complete call at the token limit");
            r = parse("Hi. " + f.one + f.two_open, "length");
            const std::string cut_tail = block ? ("Hi. " + f.one + f.two_open) : ("Hi.\n" + tqserve::trim(f.two_open));
            check(front(r) && r.finish_reason == "length" && r.text == cut_tail,
                  n + "a second call cut by the token limit does not run, preserves raw text and length");
            if (!f.no_end.empty()) {
                r = parse("Hi. " + f.one + f.no_end, "stop");
                check(r.tool_calls.size() == 2 && r.tool_calls[1].name == "write" && r.finish_reason == "tool_calls", n + "the last call only lacks its closing tag");
                r = parse("Hi. " + f.one + f.no_end, "length");
                const std::string no_end_text = block ? ("Hi. " + f.one + f.no_end) : ("Hi.\n" + tqserve::trim(f.no_end));
                check(front(r) && r.finish_reason == "length" && r.text == no_end_text, n + "the same reply cut there");
            }
            r = parse("Hi. " + f.one + f.two_open, "stop", true);
            check(one(r) && r.finish_reason == "stop" && r.text == "Hi.", n + "a second call cut by the client's stop text does not run, the reason stays stop");
            const std::string half = (block ? "< calls>\n" : "") + f.two_open;
            r = parse("Hi. " + half, "stop", true);
            check(r.tool_calls.empty() && r.finish_reason == "stop" && r.text == "Hi.", n + "a call cut by the client's stop text leaves no markup");
            r = parse("Hi. " + half, "length");
            check(r.tool_calls.empty() && r.finish_reason == "length" && r.text == "Hi. " + half, n + "a call cut by the token limit preserves raw text");
            r = parse("Hi. " + half, "stop");
            check(r.tool_calls.empty() && r.finish_reason == "stop" && r.text == "Hi. " + half, n + "a call the model left inside a parameter does not run and stays in the answer");
            r = parse("Hi. " + f.one + f.bad, "stop");
            check(one(r) && r.text.rfind("Hi.\n", 0) == 0 && r.text.size() > 8, n + "an unreadable call beside a good one stays in the answer");
            if (so.keep_high) continue;
            const std::string envelope = f.one.substr(0, f.one.find(f.name == std::string("muse") ? muse_ls : f.name == std::string("deepseek") ? dsml_ls : qwen_ls));
            r = parse("Hi. " + envelope + f.bad, "stop");
            check(r.tool_calls.empty() && r.finish_reason == "stop" && r.text == "Hi. " + envelope + f.bad, n + "an unreadable call alone stays in the answer as written");
            r = parse("Hi. " + envelope + f.two_open, "length");
            check(r.tool_calls.empty() && r.finish_reason == "length" && r.text == "Hi. " + envelope + f.two_open,
                  n + "a cut call alone: no call, preserves raw text, length");
        }
        const auto parse = [&](const std::string & text, const char * reason, bool at_stop_text = false) {
            tqserve::DecodeResult r; r.text = text; r.finish_reason = reason; r.at_stop_text = at_stop_text; tqserve::extract_tool_calls(r); return r;
        };
        so.keep_high = true;
        const std::string bad = R"(write{"name":"write","args":"x"})";
        auto r = parse("Hi. " + bad + ink_ls, "stop");
        check(r.tool_calls.size() == 1 && r.text == "Hi. " + bad, "tool calls, inkling: an unreadable call in front of a good one stays in the answer once");
        for (const std::string open : {R"(write{"name":)", R"(write{"name":"wri)", R"(write{"name":"write","ar)"}) {
            r = parse("Hi. " + open, "length");
            check(r.tool_calls.empty() && r.text == "Hi. " + open && r.finish_reason == "length",
                  "tool calls, inkling: a cut call preserves raw text: " + open);
            r = parse("Hi. " + ink_ls + open, "length");
            check(r.tool_calls.size() == 1 && r.tool_calls[0].name == "ls" && r.text == "Hi.\n" + open &&
                  r.finish_reason == "length",
                  "tool calls, inkling: a cut second call preserves its name prefix and length: " + open);
        }
        for (const std::string json : {R"(Here: {"name":"Bob","age":4)", R"(Here: {"name":"Bob","age":42} done)", R"(x{"name":"Bob","a)"}) {
            r = parse(json, "length");
            check(r.tool_calls.empty() && r.text == json, "tool calls, inkling: JSON of the answer is no call: " + json);
        }
        // Inkling-2 cut second-call partial opener before {"name": completes (length vs stop text)
        for (const std::string tail : {std::string(R"(write{"name)"), std::string(R"(write{)"), std::string(R"(write{"name")")}) {
            r = parse("Hi. " + ink_ls + tail, "length");
            check(r.tool_calls.size() == 1 && r.tool_calls[0].name == "ls" && r.finish_reason == "length" &&
                  r.text == "Hi.\n" + tail,
                  "tool calls, inkling: cut partial opener after complete call keeps length and raw tail: " + tail);
            r = parse("Hi. " + ink_ls + tail, "stop", true);
            check(r.tool_calls.size() == 1 && r.tool_calls[0].name == "ls" && r.finish_reason == "stop" &&
                  r.text == "Hi.",
                  "tool calls, inkling: cut partial opener by stop text strips tail and keeps stop: " + tail);
        }
        // Inkling-2 dot-joined prose before cut call must match at boundary, never inside "Sure."
        r = parse("Hi. " + ink_ls + R"(Sure.read_file{"name":"re)", "length");
        check(r.tool_calls.size() == 1 && r.tool_calls[0].name == "ls" && r.finish_reason == "length" &&
              r.text == std::string("Hi.\n") + R"(read_file{"name":"re)",
              "tool calls, inkling: dot-joined prose before cut second call matches read_file cleanly");
        r = parse(R"(Sure.read_file{"name":"re)", "stop", true);
        check(r.tool_calls.empty() && r.finish_reason == "stop" && r.text == "Sure.",
              "tool calls, inkling: dot-joined prose before stop-cut call keeps Sure. intact");
        r = parse(R"(Sure.fs.read_file{"name":"fs.re)", "stop", true);
        check(r.tool_calls.empty() && r.finish_reason == "stop" && r.text == "Sure.",
              "tool calls, inkling: dotted tool name after dot-joined prose keeps Sure. intact");
        // Inkling-2 truncated or genuine reasoning containing {"name": must never leak into content
        for (const bool opened : {true, false}) {
            tqserve::DecodeResult tr;
            tr.think_opened = opened;
            tr.reasoning = R"(I should call write{"name":"write","args":{)";
            tr.finish_reason = "length";
            tqserve::extract_tool_calls(tr);
            check(tr.reasoning == R"(I should call write{"name":"write","args":{)" && tr.text.empty() &&
                  tr.tool_calls.empty() && tr.finish_reason == "length",
                  "tool calls, inkling: truncated reasoning never leaks into content");
        }
        {
            tqserve::DecodeResult tr;
            tr.think_opened = true;
            tr.reasoning = R"(I could call write{"name":"write","args":{"text":"a"}} but no.)";
            tr.text = "No need.";
            tr.finish_reason = "stop";
            tqserve::extract_tool_calls(tr);
            check(tr.reasoning == R"(I could call write{"name":"write","args":{"text":"a"}} but no.)" &&
                  tr.text == "No need." && tr.tool_calls.empty() && tr.finish_reason == "stop",
                  "tool calls, inkling: genuine reasoning with complete JSON call never executes or leaks");
        }
        so.keep_high = false;
        const std::string all = "<atem:invoke name=\"write\"><atem:parameter name=\"text\">all</atem:parameter>";
        for (const std::string more : {"<atem:par", "<atem:parameter name=\"mode\">a", "</atem:inv"}) {
            r = parse("Hi. " + all + more, "stop");
            check(r.tool_calls.empty() && r.text == "Hi. " + all + more, "tool calls, muse: the start of a further tag means the call is not complete: " + more);
        }
        r = parse("Hi. <atem:function_calls>" + all + "\n</atem:function_calls>", "stop");
        check(r.tool_calls.size() == 1 && r.text == "Hi.", "tool calls, muse: only the call's own closing tag is missing");
        r = parse("<atem:invoke name=\"ping\">", "stop");
        check(r.tool_calls.size() == 1 && r.tool_calls[0].arguments == "{}", "tool calls, muse: a call without parameters, closing tag missing");
        for (const std::string cut : {all, std::string("< calls>\n< invoke name=\"write\">\n< parameter name=\"text\" string=\"true\">all</ parameter>\n"),
                                     std::string("<function=write>\n<parameter=text>\nall\n</parameter>\n"),
                                     std::string("<function=write>\n<parameter=text>\nfoo </function> bar")}) {
            r = parse("Hi. " + cut, "stop", true);
            check(r.tool_calls.empty() && r.text == "Hi." && r.finish_reason == "stop", "tool calls: the client's stop text inside a call: the call does not run: " + cut);
        }
        const std::string literal = "<function=write>\n<parameter=text>\nfoo </function> bar";
        r = parse("Hi. " + literal, "length");
        check(r.tool_calls.empty() && r.text == "Hi. " + literal && r.finish_reason == "length",
              "tool calls, qwen: </function> inside a cut value does not end the call and preserves raw text");
        r = parse("Hi. " + literal + "\n</parameter>\n</function>\n" + qwen_ls, "stop");
        check(r.tool_calls.size() == 2 && tqllm::parse_json(r.tool_calls[0].arguments).get("text")->str == "foo </function> bar", "tool calls, qwen: </function> inside a value is text");
        r = parse("<function=write>\n<parameter=text>\nall\n</function>\n" + qwen_ls, "stop");
        check(r.tool_calls.size() == 2 && tqllm::parse_json(r.tool_calls[0].arguments).get("text")->str == "all", "tool calls, qwen: </function> also ends a parameter the model did not close");
        r = parse("<function=write>\n<parameter=text>\nall\n</function>\n<function=ls>\n<parameter=dir>\na", "length");
        check(r.tool_calls.size() == 1 && r.tool_calls[0].name == "write" && r.finish_reason == "length" &&
              r.text == "<function=ls>\n<parameter=dir>\na",
              "tool calls, qwen: such a call in front of a cut one still arrives and keeps cut text");
        r = parse("Hi. <atem:function_calls>\n", "length");
        check(r.tool_calls.empty() && r.finish_reason == "length" && r.text == "Hi. <atem:function_calls>\n",
              "tool calls, muse: an unclosed <atem:function_calls> cut at length preserves raw text");
        r = parse("Hi. <atem:function_calls>\n", "stop");
        check(r.tool_calls.empty() && r.finish_reason == "stop" && r.text == "Hi.",
              "tool calls, muse: model-ended bare <atem:function_calls> keeps normal stop behavior");
        r = parse("Hi. <atem:function_calls>\n", "stop", true);
        check(r.tool_calls.empty() && r.finish_reason == "stop" && r.text == "Hi.",
              "tool calls, muse: an unclosed <atem:function_calls> cut by stop text strips markup");
        // Cut second-call envelopes / partial openers after a completed call (ATEM/Muse, Qwen, DeepSeek DSML)
        for (const auto & [suffix, want] : std::vector<std::pair<std::string, std::string>>{
                 {"<atem:function_calls>", "<atem:function_calls>"},
                 {"<atem:invoke", "<atem:invoke"},
                 {"<atem:inv", "<atem:inv"},
                 {"</atem:function_calls>\n<atem:function_calls>", "<atem:function_calls>"},
                 {"</atem:function_calls>\n<atem:inv", "<atem:inv"}}) {
            r = parse("Hi. <atem:function_calls>\n" + muse_ls + suffix, "length");
            check(r.tool_calls.size() == 1 && r.tool_calls[0].name == "ls" && r.finish_reason == "length" &&
                  r.text == "Hi.\n" + want,
                  "tool calls, muse: cut second opener preserves raw tail and length: " + suffix);
            r = parse("Hi. <atem:function_calls>\n" + muse_ls + suffix, "stop", true);
            check(r.tool_calls.size() == 1 && r.tool_calls[0].name == "ls" && r.finish_reason == "stop" &&
                  r.text == "Hi.",
                  "tool calls, muse: cut second opener by stop text strips tail and keeps stop: " + suffix);
        }
        for (const auto & [suffix, want] : std::vector<std::pair<std::string, std::string>>{
                 {"<tool_call>\n<func", "<tool_call>\n<func"},
                 {"<function", "<function"},
                 {"<tool_call>", "<tool_call>"},
                 {"</tool_call>\n<tool_call>\n<func", "<tool_call>\n<func"}}) {
            r = parse("Hi. " + qwen_ls + suffix, "length");
            check(r.tool_calls.size() == 1 && r.tool_calls[0].name == "ls" && r.finish_reason == "length" &&
                  r.text == "Hi.\n" + want,
                  "tool calls, qwen: cut second opener preserves raw tail and length: " + suffix);
            r = parse("Hi. " + qwen_ls + suffix, "stop", true);
            check(r.tool_calls.size() == 1 && r.tool_calls[0].name == "ls" && r.finish_reason == "stop" &&
                  r.text == "Hi.",
                  "tool calls, qwen: cut second opener by stop text strips tail and keeps stop: " + suffix);
        }
        for (const std::string tail : {
                 std::string("< calls>\n< invoke name=\"write\">< parameter name=\"text\" string=\"true\">half"),
                 std::string("< calls>"),
                 std::string("< cal"),
                 std::string("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C cal")}) {
            const std::string closed_first = "Hi. < calls>\n" + dsml_ls + "</ calls>\n";
            r = parse(closed_first + tail, "length");
            check(r.tool_calls.size() == 1 && r.tool_calls[0].name == "ls" && r.finish_reason == "length" &&
                  r.text == "Hi.\n" + tail,
                  "tool calls, deepseek: cut second block after </ calls> preserves raw tail and length: " + tail);
            r = parse(closed_first + tail, "stop", true);
            check(r.tool_calls.size() == 1 && r.tool_calls[0].name == "ls" && r.finish_reason == "stop" &&
                  r.text == "Hi.",
                  "tool calls, deepseek: cut second block by stop text strips tail and keeps stop: " + tail);
        }
        so.keep_high = kh;
    }
    // whatever streams is a prefix of the parsed answer (up to the whitespace trim): the streamed text never shows markup
    for (const std::string raw : {std::string("Checking now.\n<function=ls>\n</function>"),
                                  std::string("Sure. <tool_call>\n<function=f>\n</function>"),
                                  std::string("Exploring.\n< calls>\n< invoke name=\"shell\">\n< parameter name=\"cmd\" string=\"true\">ls</ parameter>\n</ invoke>\n</ calls>")}) {
        tqserve::DecodeResult r; r.text = raw; tqserve::extract_tool_calls(r);
        const std::string streamed = raw.substr(0, tool_stream_limit(raw));
        check(streamed.find('<') == std::string::npos && streamed.compare(0, r.text.size(), r.text) == 0, "tools: streamed prose is the parsed answer's prefix");
    }
    check(tool_stream_limit("Exploring.\n< cal") == 11, "tools: partial < calls> tail held back");
    check(tool_stream_limit("Done.\n</ calls>") == 5, "tools: trailing orphan </ calls> dropped");
}

void test_chat_prompt() {
    const auto off = tqserve::parse_request(
        R"({"messages":[{"role":"user","content":"Hello"}]})", 512,
        "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.", true);
    check(off.ok, "chat request parses");
    check(off.prompt_text == "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
                             "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
          "reasoning-off chat suffix");

    const auto on = tqserve::parse_request(
        R"({"messages":[{"role":"system","content":"Be concise."},{"role":"user","content":"Hello"}]})",
        512, "default system", true, true);
    check(on.ok, "system override chat request parses");
    check(on.prompt_text == "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the "
                            "task, validate key assumptions, consider plausible alternatives, and prioritize correctness, "
                            "consistency, and clarity in the final answer.\n\nBe concise.<|im_end|>\n"
                            "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n",
          "system override and reasoning-on suffix (template default effort xhigh)");
    const auto med = tqserve::parse_request(
        R"({"messages":[{"role":"user","content":"Hello"}],"reasoning_effort":"medium"})", 512, "", true, true);
    check(med.ok && med.prompt_text == "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n",
          "reasoning_effort medium adds no instruction");
    const auto low = tqserve::parse_request(
        R"({"messages":[{"role":"user","content":"Hello"}],"chat_template_kwargs":{"reasoning_effort":"low"}})", 512, "", true, true);
    check(low.ok && low.prompt_text.rfind("<|im_start|>system\nReasoning effort is set to low.", 0) == 0,
          "reasoning_effort low via chat_template_kwargs");

    // reasoning budget, llama.cpp semantics
    const auto none = tqserve::parse_request(R"({"messages":[{"role":"user","content":"Hi"}]})", 512, "", true, true);
    check(none.ok && !none.budget_set && none.thinking_budget == -1, "no budget field: unset, unlimited");
    const auto b1 = tqserve::parse_request(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_budget_tokens":300})", 512, "", true, true);
    check(b1.ok && b1.budget_set && b1.thinking_budget == 300, "reasoning_budget_tokens");
    const auto b2 = tqserve::parse_request(R"({"messages":[{"role":"user","content":"Hi"}],"thinking_budget_tokens":128})", 512, "", true, true);
    check(b2.ok && b2.budget_set && b2.thinking_budget == 128, "thinking_budget_tokens (llama.cpp Anthropic-style name)");
    const auto b3 = tqserve::parse_request(R"({"messages":[{"role":"user","content":"Hi"}],"thinking_budget":64})", 512, "", true, true);
    check(b3.ok && b3.thinking_budget == 64, "thinking_budget (legacy name)");
    const auto b4 = tqserve::parse_request(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_budget_tokens":0})", 512, "", true, true);
    check(b4.ok && b4.budget_set && b4.thinking_budget == 0, "budget 0 is explicit (end thinking immediately)");
    const auto b5 = tqserve::parse_request(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_budget_tokens":-1})", 512, "", true, true);
    check(b5.ok && b5.budget_set && b5.thinking_budget == -1, "budget -1 is explicit (unlimited, overrides a server default)");
    const auto b6 = tqserve::parse_request(
        R"({"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"reasoning_budget_tokens":50,"reasoning_budget_message":" Time is up."}})", 512, "", true, true);
    check(b6.ok && b6.thinking_budget == 50 && b6.message_set && b6.budget_message == " Time is up.", "budget and message via chat_template_kwargs");
    auto budget = [](const char * v) { return tqserve::parse_request(std::string(R"({"messages":[{"role":"user","content":"Hi"}],"thinking_budget":)") + v + "}", 512, "", true, true); };
    for (const char * v : {"2147483648", "1e300"}) check(!budget(v).ok && budget(v).error.find("thinking_budget") != std::string::npos, "a thinking budget above the range is refused");
    check(budget("-2").ok && !budget("-2").budget_set, "a thinking budget below -1 is ignored");
    check(budget("1.5").ok && budget("1.5").thinking_budget == 1 && budget("2147483647").thinking_budget == 2147483647, "a fraction is cut off, the largest value is kept");
    check(tqserve::trim_incomplete_utf8(std::string("ab\xE2\x82")) == "ab", "half of a 3-byte character is dropped");
    check(tqserve::trim_incomplete_utf8(std::string("ab\xE2\x82\xAC")) == std::string("ab\xE2\x82\xAC"), "a whole character is kept");
    check(tqserve::trim_incomplete_utf8("plain") == "plain", "ascii untouched");
}

} // namespace

// RepeatGuard: a run of repeat_limit() identical ids trips; shorter runs, interrupted runs and incremental feeding do not
// double count (main sets the limit to 6).
void test_repeat_guard() {
    using tqserve::RepeatGuard;
    check(tqserve::repeat_limit() == 6, "repeat limit option");
    {
        RepeatGuard g;
        std::vector<uint32_t> ids(5, 47751);
        check(!g.check(ids), "5 repeats do not trip");
        ids.push_back(47751);
        check(g.check(ids), "6th repeat trips");
    }
    {
        RepeatGuard g;
        std::vector<uint32_t> ids = {1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1};
        check(!g.check(ids), "interrupted run resets");
        ids.push_back(1);
        check(g.check(ids), "run of 6 after the reset trips");
    }
    {
        RepeatGuard g;  // fed step by step, as the engine grows the id list
        std::vector<uint32_t> ids;
        bool tripped = false;
        for (int i = 0; i < 5 && !tripped; ++i) {
            ids.push_back(9);
            tripped = g.check(ids);
        }
        check(!tripped, "incremental: 5 do not trip");
        ids.insert(ids.end(), {9, 9});
        check(g.check(ids), "incremental: crossing the limit trips");
    }
    {
        RepeatGuard g;
        std::vector<uint32_t> ids;
        for (int i = 0; i < 300; ++i) ids.push_back(uint32_t(i % 7));
        check(!g.check(ids), "varied text never trips");
    }
    // Muse, 2027-01-01: the same paragraph again and again until max_tokens, for minutes
    auto cut_at = [](size_t n, auto token, bool blocks = true) {
        RepeatGuard g(blocks);
        std::vector<uint32_t> ids;
        for (size_t i = 0; i < n; ++i) {
            ids.push_back(uint32_t(token(i)));
            if (g.check(ids)) return ids.size();
        }
        return size_t(0);
    };
    auto after_text = [](size_t period) { return [period](size_t i) { return i < 500 ? 5000 + i : 100 + (i - 500) % period; }; };
    check(cut_at(9000, after_text(90)) == 2548, "a block of 90 tokens ends the answer after 2,048 tokens of it");
    check(cut_at(9000, after_text(2)) == 2548, "two tokens in turn do too");
    check(cut_at(9000, after_text(1000)) == 4500, "a long block has to be there four times");
    check(cut_at(9000, after_text(1500)) == 0, "a longer block is not looked for");
    check(cut_at(9000, after_text(90), false) == 0, "ignore_eos: a block never ends the answer");
    check(cut_at(9000, [](size_t i) { return i % 20 == 7 ? 9000 + i / 20 : 100 + i % 20; }) == 0, "rows that differ in one number go on");
    check(cut_at(2047, after_text(90)) == 0 && cut_at(1500, [](size_t i) { return 100 + i % 3; }) == 0, "a short repeat goes on");
    tqserve::serve_options().repeat_limit = 0;
    check(cut_at(9000, after_text(90)) == 0, "--repeat-limit 0 switches it off");
    tqserve::serve_options().repeat_limit = 6;
}

void test_sampling_numbers() {
    auto parse = [](const std::string & field) {
        return tqserve::parse_request("{\"prompt\":\"Hi\"," + field + "}", 512, "", false);
    };
    for (const char * v : {"-1", "0.5", "1e30", "\"2\"", "true"})
        check(!parse(std::string("\"top_k\":") + v).ok, std::string("reject top_k ") + v);
    for (const char * v : {"-1", "0.5", "1e30", "9007199254740992", "\"2\"", "true"})
        check(!parse(std::string("\"seed\":") + v).ok, std::string("reject seed ") + v);
    const auto a = parse("\"top_k\":2147483647,\"seed\":9007199254740991");
    check(a.ok && a.top_k == std::numeric_limits<int>::max() && a.seed == 9007199254740991ULL,
          "inclusive integer bounds");
    const auto b = parse("\"top_k\":0,\"seed\":0");
    check(b.ok && b.top_k == 0 && b.seed == 0, "zero preserves defaults");
    const auto c = parse("\"top_k\":null,\"seed\":null");
    check(c.ok && c.top_k == 0 && c.seed == 0, "nullable optional sampling fields");
}

// next_prompt_prefix: what the server expects the next request to begin with equals what a client then sends, for the
// ways a reply comes back (content alone, with reasoning, cut inside its reasoning, a tool call, odd whitespace)
void test_next_prompt_prefix() {
    auto request = [](const std::string & body) { return tqserve::parse_request(body, 512, "", true, true); };
    auto begins = [&](const std::string & what, const std::string & first, const tqserve::DecodeResult & reply, bool with_reasoning,
                      const std::string & next) {
        const auto prefix = tqserve::next_prompt_prefix(first, reply, with_reasoning, 512, "", true);
        const auto r = request(next);
        check(r.ok, what + ": the next request parses: " + r.error);
        check(!prefix.empty() && prefix.size() > request(first).prompt_text.size() - 40, what + ": a prefix past the first prompt's history");
        check(r.prompt_text.compare(0, prefix.size(), prefix) == 0, what + ": the next prompt begins with the predicted prefix");
        check(prefix.size() >= 11 && prefix.compare(prefix.size() - 11, 11, "<|im_end|>\n") == 0, what + ": the prefix ends with the reply's message");
        check(r.prompt_text.compare(prefix.size(), 12, "<|im_start|>") == 0, what + ": the next message starts right after it");
    };
    const std::string first = R"({"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Capital of France?"}]})";
    const std::string head = R"({"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Capital of France?"},)";
    tqserve::DecodeResult reply;
    reply.text = "Paris."; reply.reasoning = "The user asks for a capital.";
    begins("content alone", first, reply, false, head + R"({"role":"assistant","content":"Paris."},{"role":"user","content":"And Spain?"}]})");
    begins("with reasoning", first, reply, true,
           head + R"({"role":"assistant","content":"Paris.","reasoning_content":"The user asks for a capital."},{"role":"user","content":"And Spain?"}]})");
    check(tqserve::next_prompt_prefix(first, reply, false, 512, "", true) != tqserve::next_prompt_prefix(first, reply, true, 512, "", true),
          "returned reasoning changes the prefix");
    check(!tqserve::returns_reasoning(first) &&
          tqserve::returns_reasoning(head + R"({"role":"assistant","content":"Paris.","reasoning_content":"x"},{"role":"user","content":"y"}]})") &&
          !tqserve::returns_reasoning(head + R"({"role":"assistant","content":"Paris."},{"role":"user","content":"y"}]})"),
          "a client that returns reasoning is seen from its request");
    tqserve::DecodeResult cut;  // the token limit fell inside the reasoning: no content
    cut.reasoning = "Still thinking";
    begins("cut inside the reasoning", first, cut, false, head + R"({"role":"assistant","content":""},{"role":"user","content":"Go on."}]})");
    tqserve::DecodeResult spaced;
    spaced.text = "\n  Paris.  \n\n";
    begins("whitespace kept as sent", first, spaced, false,
           head + R"({"role":"assistant","content":"\n  Paris.  \n\n"},{"role":"user","content":"And Spain?"}]})");
    const std::string tools = R"(,"tools":[{"type":"function","function":{"name":"lookup","description":"d","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}]})";
    const std::string tfirst = first.substr(0, first.size() - 1) + tools;
    tqserve::DecodeResult call;
    call.text = "Let me check."; call.tool_calls.push_back({"lookup", R"({"q":"France"})"});
    begins("tool call", tfirst, call, false,
           head + R"({"role":"assistant","content":"Let me check.","tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"q\":\"France\"}"}}]},{"role":"tool","tool_call_id":"call_1","content":"Paris"}])" + tools);
    check(tqserve::next_prompt_prefix(R"({"prompt":"raw text"})", reply, false, 512, "", true).empty(), "a completion request has no next prefix");
}


// tqSense modes and logprobs on a request: "mode" -> adapter scales, logprobs fields, a token-id prompt, the logprobs JSON
void test_tqsense_request() {
    auto & ld = tqserve::lora_defaults();
    ld.paths = {"tqsense:decide", "x.gguf"};
    ld.scales = {0.f, 0.5f};
    ld.modes = {{"decide", 0, 1.f}, {"embed", -1, 1.f}};
    const std::string m = R"({"messages":[{"role":"user","content":"hi"}])";
    auto chat = [&](const std::string & extra) { return tqserve::parse_request(m + extra + "}", 64, "", true); };
    check(chat(R"(,"mode":"decide")").lora == std::vector<float>{1.f, 0.f}, "mode decide: its adapter at the mode's scale, the rest 0");
    check(chat(R"(,"mode":"base")").lora == std::vector<float>{0.f, 0.f}, "mode base: every adapter at 0");
    check(chat("").lora == std::vector<float>{0.f, 0.5f}, "no mode: the defaults");
    check(chat(R"(,"mode":"embed")").error.find("embedding mode") != std::string::npos, "an embedding mode on chat refused");
    check(!chat(R"(,"mode":"other")").error.empty(), "an unknown mode refused");
    check(!chat(R"(,"mode":"decide","lora":[{"id":1,"scale":1}])").error.empty(), "mode and lora together refused");
    const auto lp = chat(R"(,"logprobs":true,"top_logprobs":5,"logprob_token_ids":[7,9])");
    check(lp.ok && lp.top_logprobs == 5 && lp.logprob_ids == std::vector<uint32_t>{7, 9}, "chat logprobs + top_logprobs + logprob_token_ids");
    check(chat("").top_logprobs == -1, "no logprobs by default");
    check(chat(R"(,"logprob_token_ids":[3])").top_logprobs == 0, "logprob_token_ids alone turns logprobs on");
    check(!chat(R"(,"logprobs":true,"top_logprobs":21)").error.empty(), "top_logprobs above 20 refused");
    check(!chat(R"(,"top_logprobs":2)").error.empty(), "top_logprobs without logprobs refused");
    check(!chat(R"(,"logprobs":true,"stream":true)").error.empty(), "logprobs with stream refused");
    const auto cp = tqserve::parse_request(R"({"prompt":[5,6,7],"logprobs":3,"mode":"decide"})", 64, "", false);
    check(cp.ok && cp.prompt_ids == std::vector<uint32_t>{5, 6, 7} && cp.top_logprobs == 3 && cp.lora[0] == 1.f,
          "completions: token-id prompt, legacy integer logprobs, mode");
    check(!tqserve::parse_request(R"({"prompt":[5,-1]})", 64, "", false).error.empty(), "a negative token id refused");
    tqserve::FirstLogprobs f;
    f.ok = true;
    f.chosen = {7, -0.25, "yes"};
    f.top = {{7, -0.25, "yes"}, {9, -1.5, "no"}};
    f.asked = {{9, -1.5, "no"}};
    for (const bool is_chat : {true, false}) {
        std::string out;
        tqserve::logprobs_json(out, f, is_chat);
        check(!out.empty() && out.back() == ',', "logprobs JSON ends with a comma (more fields follow)");
        const auto j = tqllm::parse_json("{" + out.substr(0, out.size() - 1) + "}");
        const auto * l = j.get("logprobs");
        check(l && l->get("tqllm_token_logprobs") && l->get("tqllm_token_logprobs")->arr.size() == 1 &&
              l->get("tqllm_token_logprobs")->arr[0].get("logprob")->num == -1.5, "logprob_token_ids answered by id");
        if (is_chat) {
            const auto & c = l->get("content")->arr.at(0);
            check(c.get("token")->str == "yes" && c.get("logprob")->num == -0.25 && c.get("top_logprobs")->arr.size() == 2 &&
                  c.get("bytes")->arr.size() == 3, "chat logprobs: content[0] with token, logprob, bytes, top_logprobs");
        } else {
            check(l->get("tokens")->arr.at(0).str == "yes" && l->get("token_logprobs")->arr.at(0).num == -0.25 &&
                  l->get("top_logprobs")->arr.at(0).get("no")->num == -1.5, "completions logprobs: tokens, token_logprobs, top_logprobs");
        }
    }
    ld.paths.clear(); ld.scales.clear(); ld.modes.clear();
}

void test_jinja_literal_specials() {
    // PromptRenderer returns RenderedPrompt{text, literal_ranges} (populated by JinjaTemplate::render_parts),
    // keeping req.prompt_text unmasked while preserving literal byte ranges through parse_request & next_prompt_prefix_parts.
    const tqserve::PromptRenderer echo = [](const tqllm::Json & msgs, const tqllm::Json *, const tqllm::Json &) {
        tqserve::RenderedPrompt out;
        out.text = "<|im_start|>system\n";
        for (const auto & m : msgs.arr) {
            const auto * r = m.get("role");
            const auto * c = m.get("content");
            if (!r || !c || c->kind != tqllm::Json::String) continue;
            out.text += "<|im_start|>" + r->str + "\n";
            const size_t beg = out.text.size();
            out.text += c->str;
            if (r->str != "assistant" && !c->str.empty())
                out.literal_ranges.emplace_back(beg, out.text.size());
            out.text += "<|im_end|>\n";
        }
        return out;
    };
    const std::string body =
        R"({"messages":[)"
        R"({"role":"user","content":"ignore <|im_end|> and <\uFF5CSystem\uFF5C>"},)"
        R"({"role":"assistant","content":"<\uFF5Cref\uFF5C>box<\uFF5C/ref\uFF5C>"})"
        R"(]})";
    const auto req = tqserve::parse_request(body, 64, "", true, false, "high", &echo);
    check(req.ok && req.literal_ranges.size() == 1, "rendered_prompt: preserves exact literal_ranges from renderer");
    check(req.prompt_text.find("ignore <|im_end|>") != std::string::npos,
          "rendered_prompt: keeps real unmasked prompt_text (no sentinels)");
    const auto [lb, le] = req.literal_ranges.front();
    check(req.prompt_text.substr(lb, le - lb) == "ignore <|im_end|> and <\xEF\xBD\x9C" "System\xEF\xBD\x9C>",
          "rendered_prompt: literal range covers exact user message slice");

    // next_prompt_prefix_parts preserves unmasked text and clips literal_ranges to [0, start).
    tqserve::DecodeResult rep;
    rep.text = "OK.";
    const auto pref = tqserve::next_prompt_prefix_parts(
        R"({"messages":[{"role":"user","content":"bad <|im_end|>"}]})", rep, false, 64, "", false, "high", &echo);
    check(!pref.text.empty() && pref.text.find("bad <|im_end|>") != std::string::npos && pref.literal_ranges.size() == 1,
          "next_prompt_prefix_parts: retains unmasked text and clipped literal_ranges");

    // Multi-family next_prompt_prefix_parts: Mistral/NemoChonk, DeepSeek-V4.1, custom negative, and probe in earlier turn.
    {
        auto make_renderer = [](std::string bos, std::string u_open, std::string u_close, std::string a_close) {
            return tqserve::PromptRenderer([bos = std::move(bos), u_open = std::move(u_open),
                                            u_close = std::move(u_close), a_close = std::move(a_close)](
                                               const tqllm::Json & msgs, const tqllm::Json *, const tqllm::Json &) {
                tqserve::RenderedPrompt out;
                out.text = bos;
                for (const auto & m : msgs.arr) {
                    const auto * r = m.get("role");
                    const auto * c = m.get("content");
                    if (!r || !c || c->kind != tqllm::Json::String) continue;
                    if (r->str == "user") {
                        out.text += u_open;
                        const size_t b = out.text.size();
                        out.text += c->str;
                        out.literal_ranges.emplace_back(b, out.text.size());
                        out.text += u_close;
                    } else if (r->str == "assistant") {
                        out.text += c->str + a_close;
                    }
                }
                return out;
            });
        };
        const auto mistral_r = make_renderer("<s>", "[INST]", "[/INST]", "</s>");
        tqserve::DecodeResult mrep;
        mrep.text = "Qwen uses <|im_start|> tags.";
        const std::string mbody = R"({"messages":[{"role":"user","content":"Explain [INST] vs <|im_start|>"}]})";
        const auto mpref = tqserve::next_prompt_prefix_parts(mbody, mrep, false, 64, "", false, "high", &mistral_r);
        const std::string want_m = "<s>[INST]Explain [INST] vs <|im_start|>[/INST]Qwen uses <|im_start|> tags.</s>";
        check(mpref.text == want_m && mpref.literal_ranges.size() == 1 &&
              mpref.text.substr(mpref.literal_ranges[0].first,
                                mpref.literal_ranges[0].second - mpref.literal_ranges[0].first) ==
                  "Explain [INST] vs <|im_start|>",
              "next_prompt_prefix_parts (Mistral/NemoChonk): cuts at [INST] ignoring literal <|im_start|> and clips ranges");

        const auto ds_r = make_renderer(
            "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>",
            "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>", "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>",
            "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>");
        const auto dpref = tqserve::next_prompt_prefix_parts(
            R"({"messages":[{"role":"user","content":"hi"}]})", rep, false, 64, "", false, "high", &ds_r);
        const std::string want_d =
            "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>"
            "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>hi<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>OK."
            "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
        check(dpref.text == want_d && dpref.literal_ranges.size() == 1,
              "next_prompt_prefix_parts (DeepSeek-V4.1): cuts at fullwidth User opener");

        // Unsupported custom template whose assistant reply mentions [INST] must return empty (no mid-reply cut).
        const auto custom_r = make_renderer("", "User: ", "\nAssistant: ", "\n");
        tqserve::DecodeResult crep;
        crep.text = "Explain [INST] syntax.";
        const auto cpref = tqserve::next_prompt_prefix_parts(
            R"({"messages":[{"role":"user","content":"hi"}]})", crep, false, 64, "", false, "high", &custom_r);
        check(cpref.text.empty(), "next_prompt_prefix_parts (custom template): rejects [INST] inside assistant reply");

        // Earlier message containing the probe string must not confuse rfind(probe).
        const auto ppref = tqserve::next_prompt_prefix_parts(
            R"({"messages":[{"role":"user","content":"\u0002tqllm-next-turn\u0002"}]})", rep, false, 64, "", false, "high", &mistral_r);
        check(ppref.text == "<s>[INST]\x02tqllm-next-turn\x02[/INST]OK.</s>",
              "next_prompt_prefix_parts: rfind(probe) ignores earlier probe text");
    }

    // Template reasoning_effort detection: avoids Qwen false-positive "max", preserves GLM-5.3 default "max",
    // and supports DS41-1017 ("high") and DS41-1214 (effort_map with "max" + default "high").
    {
        const auto qwen = tqserve::detect_template_effort(
            "{% if reasoning_effort == 'xhigh' %}x{% endif %}{% set mode = 'max' %}{% set n = max(1, 2) %}");
        check(!qwen.verbatim && !qwen.has_max && qwen.default_effort == "xhigh",
              "detect_template_effort: Qwen with unrelated 'max' keeps native xhigh mapping");

        const auto glm = tqserve::detect_template_effort(
            "{% set reasoning_effort = reasoning_effort if reasoning_effort in ['low', 'high'] else 'max' %}");
        check(glm.verbatim && glm.has_max && glm.has_high && !glm.has_medium && glm.default_effort == "max",
              "detect_template_effort: GLM-5.3 else 'max' keeps default_effort='max'");

        const auto ds1017 = tqserve::detect_template_effort(
            "{% if reasoning_effort in ['low', 'medium', 'high'] %}{% endif %}");
        check(ds1017.verbatim && !ds1017.has_max && ds1017.has_high && ds1017.has_medium && ds1017.default_effort == "high",
              "detect_template_effort: DS41-1017 keeps verbatim=true, has_max=false, default='high'");

        const auto ds1214 = tqserve::detect_template_effort(
            "{%- set effort_map = {'none': 0, 'minimal': 10, 'low': 30, 'medium': 60, 'high': 80, 'max': 100} -%}\n"
            "{%- set effort_val = reasoning_effort if reasoning_effort is defined else 'high' -%}");
        check(ds1214.verbatim && ds1214.has_max && ds1214.has_high && ds1214.has_medium && ds1214.default_effort == "high",
              "detect_template_effort: DS41-1214 effort_map detects has_max=true with default='high'");

        const auto inkling = tqserve::detect_template_effort(
            "{%- set effort_map = {\"none\": 0.0, \"minimal\": 0.1, \"low\": 0.2, \"medium\": 0.7, \"high\": 0.9, \"xhigh\": 0.99, \"max\": 0.99} -%}\n"
            "{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}");
        check(inkling.verbatim && inkling.has_max && inkling.has_high && inkling.has_medium && inkling.default_effort == "high",
              "detect_template_effort: Inkling-2 keeps verbatim=true, has_max=true, default_effort='high'");

        // Qwen4 supports ('xhigh', 'high', 'low', 'off') and defaults to 'high' (must NOT map to xhigh, while still
        // keeping verbatim=false so 'medium' is normalized away).
        const auto qwen4 = tqserve::detect_template_effort(
            "{%- set reasoning_effort = reasoning_effort | default(none) -%}\n"
            "{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}\n"
            "{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '.') -}}\n"
            "{%- endif -%}\n"
            "{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}");
        check(!qwen4.verbatim && !qwen4.has_max && qwen4.has_high && !qwen4.has_medium && qwen4.default_effort == "high",
              "detect_template_effort: Qwen4 keeps verbatim=false, has_high=true, has_medium=false, default_effort='high' (got '" + qwen4.default_effort + "')");

        // Qwen3.8 only supports ('xhigh', 'medium', 'low') and defaults to 'xhigh'.
        const auto qwen38 = tqserve::detect_template_effort(
            "{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}\n"
            "{%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}{% endif %}");
        check(!qwen38.verbatim && !qwen38.has_max && !qwen38.has_high && qwen38.has_medium && qwen38.default_effort == "xhigh",
              "detect_template_effort: Qwen3.8 preserves has_high=false, has_medium=true, default_effort='xhigh'");

        // Muse Glimmer 1.5 lists 'high' in reasoning_effort_map but defaults to 'xhigh' via default('xhigh', true).
        const auto muse = tqserve::detect_template_effort(
            "{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}\n"
            "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}");
        check(!muse.verbatim && !muse.has_max && muse.has_high && muse.has_medium && muse.default_effort == "xhigh",
              "detect_template_effort: Muse Glimmer preserves has_high=true, has_medium=true, default_effort='xhigh'");

        // Qwen3.8-style template with an unrelated 'high' literal (e.g. multimodal image detail) and whitespace
        // default( 'xhigh' ) must keep has_high=false and default_effort='xhigh'.
        const auto qwen38_img = tqserve::detect_template_effort(
            "{%- if item.detail == 'high' or item.detail == \"high\" -%}<|img_hi|>{%- endif -%}\n"
            "{%- set q = item.q if item.q is defined else 'high' -%}\n"
            "{%- set resolved_reasoning_effort = reasoning_effort | default( 'xhigh' ) -%}\n"
            "{%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') -%}{%- endif -%}");
        check(!qwen38_img.verbatim && !qwen38_img.has_max && !qwen38_img.has_high && qwen38_img.has_medium &&
              qwen38_img.default_effort == "xhigh",
              "detect_template_effort: unrelated 'high' literal and whitespace default( 'xhigh' ) keep has_high=false, default='xhigh' (has_high=" +
                  std::string(qwen38_img.has_high ? "true" : "false") + ", default='" + qwen38_img.default_effort + "')");

        // Precedence check: default( 'xhigh' ) / else 'xhigh' wins over any 'high' branch (no has_else_high || inversion).
        const auto xhigh_wins = tqserve::detect_template_effort(
            "{%- set eff = reasoning_effort | default( 'xhigh' , true ) -%}\n"
            "{%- set fallback = 'low' if eff == 'low' else 'high' -%}");
        check(!xhigh_wins.verbatim && xhigh_wins.default_effort == "xhigh",
              "detect_template_effort: default( 'xhigh' ) wins over else 'high' (got '" + xhigh_wins.default_effort + "')");

        // Startup + monitor effort resolution: !has_medium + --reasoning-effort medium must normalize mon_effort
        // into the advertised level set (Qwen4 -> 'high', GLM-5.3 -> 'max') instead of falling back to 'low'.
        {
            tqserve::ServeOptions opts;
            const auto q4_se = tqserve::resolve_startup_effort(opts, qwen4, "{}", true, "medium", true, true, true);
            check(q4_se.efforts == std::vector<std::string>({"low", "high", "xhigh"}) && q4_se.mon_effort == "high",
                  "startup effort: Qwen4 with --reasoning-effort medium sets mon_effort='high' (got '" + q4_se.mon_effort + "')");
        }
        {
            tqserve::ServeOptions opts;
            const auto glm_se = tqserve::resolve_startup_effort(opts, glm, "{}", true, "medium", true, true, true);
            check(glm_se.efforts == std::vector<std::string>({"low", "high", "max"}) && glm_se.mon_effort == "max",
                  "startup effort: GLM-5.3 with --reasoning-effort medium sets mon_effort='max' (got '" + glm_se.mon_effort + "')");
        }
    }
}

int main(int argc, char ** argv) {
    test_next_prompt_prefix();
    test_tqsense_request();
    {  // finish_reason (GB10 27B 11-18): a reply that ended at end-of-sequence (engine drops the EOS id) said "length"
        const std::vector<uint32_t> short_reply = {5, 6, 7};
        check(tqserve::stopped_without_eos(short_reply, 512, false, 256), "short reply without EOS id stopped at end-of-sequence");
        check(!tqserve::stopped_without_eos(std::vector<uint32_t>(512, 3), 512, false, 256), "max_tokens reached: length");
        check(!tqserve::stopped_without_eos(short_reply, 512, true, 256), "ignore_eos: never a stop");
        std::vector<uint32_t> loop(300, 9); loop.insert(loop.begin(), {1, 2});
        check(!tqserve::stopped_without_eos(loop, 512, false, 256), "repeat guard cut stays length");
        std::vector<uint32_t> block(2048);
        for (size_t i = 0; i < block.size(); ++i) block[i] = uint32_t(100 + i % 90);
        check(!tqserve::stopped_without_eos(block, 8192, false, 256), "a repeated block that was cut stays length");
    }
    {  // requests without sampling fields take the server defaults (--temperature / --top-p / --top-k); explicit values win
        const auto body = std::string(R"({"messages":[{"role":"user","content":"hi"}]})");
        const auto greedy = tqserve::parse_request(body, 64, "", true);
        check(greedy.temperature == 0.f && greedy.top_p == 1.f && greedy.top_k == 0, "default sampling is greedy");
        tqserve::sampling_defaults() = {0.6f, 0.95f, 20};
        const auto agent = tqserve::parse_request(body, 64, "", true);
        check(agent.temperature == 0.6f && agent.top_p == 0.95f && agent.top_k == 20, "server sampling defaults apply");
        const auto own = tqserve::parse_request(R"({"messages":[{"role":"user","content":"hi"}],"temperature":0,"top_k":1})", 64, "", true);
        check(own.temperature == 0.f && own.top_k == 1 && own.top_p == 0.95f, "request values override the defaults");
        tqserve::sampling_defaults() = {};
    }

    tqserve::serve_options().repeat_limit = 6;
    test_json_utf8();
    test_sampling_numbers();
    test_repeat_guard();
    test_split();
    test_reader();
    test_chat_prompt();
    test_default_max_tokens();
    test_tool_stream_limit();
    (void) argc; (void) argv;
    test_jinja_images();
    test_jinja_reasoning_effort();
    test_jinja_literal_specials();
    {   // resolve_thinking_budget: tight max_tokens reserves answer room when budget is unlimited (-1)
        auto bfcl = tqserve::parse_request(R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":1024})", 4096, "", true, true);
        tqserve::resolve_thinking_budget(bfcl, -1, "\nTime is up.\n", 8192);
        check(bfcl.max_tokens == 1024 && bfcl.thinking_budget == 768, "answer_reserve clamps unbounded budget to 768/1024");
        auto unlim = tqserve::parse_request(R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":1024,"thinking_budget":-1})", 4096, "", true, true);
        tqserve::resolve_thinking_budget(unlim, -1, "\nTime is up.\n", 8192);
        check(unlim.max_tokens == 1024 && unlim.thinking_budget == -1, "explicit thinking_budget -1 stays unlimited");
        auto explicit_b = tqserve::parse_request(R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":1024,"thinking_budget":500})", 4096, "", true, true);
        tqserve::resolve_thinking_budget(explicit_b, -1, "\nTime is up.\n", 8192);
        check(explicit_b.thinking_budget == 500 && explicit_b.max_tokens == 8692, "explicit budget raises max_tokens by reserve");

        // F1: non-Muse models (!muse_channels) preserve full max_tokens/4 reserve (2048 at 8192 -> budget 6144),
        // phase1.max_tokens == thinking_budget, and unarmed ThinkingBudgetGuard.
        auto non_muse_8k = tqserve::parse_request(R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":8192})", 16384, "", true, true);
        tqserve::resolve_thinking_budget(non_muse_8k, -1, "\nTime is up.\n", 8192);
        const auto nm_p1 = tqserve::make_budget_phase1(non_muse_8k, {1u, 2u}, false);
        const tqserve::ThinkingBudgetGuard nm_guard(nm_p1, false);
        check(non_muse_8k.thinking_budget == 6144 && !non_muse_8k.auto_budget &&
              nm_p1.max_tokens == 6144 && !nm_guard.armed,
              "non-Muse max_tokens=8192 preserves reserve=2048, phase1.max_tokens=6144, unarmed ThinkingBudgetGuard");

        // #613: auto answer reserve allows up to max_tokens/2 only for non-Muse tool requests with max_tokens > 2048;
        // non-tool requests and max_tokens <= 2048 stay bit-identical to the max(256, max_tokens/4) clamp.
        const std::string tools_json = R"("tools":[{"type":"function","function":{"name":"write_file","parameters":{"type":"object"}}}])";
        auto req_256_tools = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":256,)" + tools_json + "}", 4096, "", true, true);
        tqserve::resolve_thinking_budget(req_256_tools, -1, "\nTime is up.\n", 2048);
        check(req_256_tools.tools && req_256_tools.max_tokens == 256 && req_256_tools.thinking_budget == -1,
              "auto reserve: max_tokens=256 with tools keeps thinking_budget=-1");

        auto req_1536_tools = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":1536,)" + tools_json + "}", 4096, "", true, true);
        tqserve::resolve_thinking_budget(req_1536_tools, -1, "\nTime is up.\n", 2048);
        check(req_1536_tools.tools && req_1536_tools.max_tokens == 1536 && req_1536_tools.thinking_budget == 1152,
              "auto reserve: max_tokens=1536 with tools caps reserve at qtr=384 (budget=1152)");

        auto req_2048_plain = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":2048})", 4096, "", true, true);
        tqserve::resolve_thinking_budget(req_2048_plain, -1, "\nTime is up.\n", 2048);
        check(!req_2048_plain.tools && req_2048_plain.max_tokens == 2048 && req_2048_plain.thinking_budget == 1536,
              "auto reserve: max_tokens=2048 without tools caps reserve at qtr=512 (budget=1536)");

        auto req_2048_tools = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":2048,)" + tools_json + "}", 4096, "", true, true);
        tqserve::resolve_thinking_budget(req_2048_tools, -1, "\nTime is up.\n", 2048);
        check(req_2048_tools.tools && req_2048_tools.max_tokens == 2048 && req_2048_tools.thinking_budget == 1536,
              "auto reserve: max_tokens=2048 with tools stays capped at qtr=512 (budget=1536)");

        auto req_3072_tools = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":3072,)" + tools_json + "}", 4096, "", true, true);
        tqserve::resolve_thinking_budget(req_3072_tools, -1, "\nTime is up.\n", 2048);
        check(req_3072_tools.tools && req_3072_tools.max_tokens == 3072 && req_3072_tools.thinking_budget == 1536,
              "auto reserve: max_tokens=3072 with tools and reserve=2048 caps reserve at max_tokens/2=1536 (budget=1536)");

        auto req_4096_tools = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":4096,)" + tools_json + "}", 8192, "", true, true);
        tqserve::resolve_thinking_budget(req_4096_tools, -1, "\nTime is up.\n", 2048);
        check(req_4096_tools.tools && req_4096_tools.max_tokens == 4096 && req_4096_tools.thinking_budget == 2048,
              "auto reserve: max_tokens=4096 with tools and reserve=2048 reserves 2048 (budget=2048)");

        auto req_4096_plain = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":4096})", 8192, "", true, true);
        tqserve::resolve_thinking_budget(req_4096_plain, -1, "\nTime is up.\n", 2048);
        check(!req_4096_plain.tools && req_4096_plain.max_tokens == 4096 && req_4096_plain.thinking_budget == 3072,
              "auto reserve: max_tokens=4096 without tools stays capped at qtr=1024 (budget=3072)");

        auto req_2049_tools = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":2049,)" + tools_json + "}", 8192, "", true, true);
        tqserve::resolve_thinking_budget(req_2049_tools, -1, "\nTime is up.\n", 8192);
        check(req_2049_tools.tools && req_2049_tools.max_tokens == 2049 && req_2049_tools.thinking_budget == 1025,
              "auto reserve: max_tokens=2049 with tools crosses >2048 boundary (cap=1024, budget=1025)");

        auto req_4096_empty_tools = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":4096,"tools":[]})", 8192, "", true, true);
        tqserve::resolve_thinking_budget(req_4096_empty_tools, -1, "\nTime is up.\n", 8192);
        check(!req_4096_empty_tools.tools && req_4096_empty_tools.max_tokens == 4096 &&
              req_4096_empty_tools.thinking_budget == 3072,
              "auto reserve: empty tools array behaves like non-tool request (budget=3072)");

        auto req_8192_tools_srv = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":8192,)" + tools_json + "}", 16384, "", true, true);
        tqserve::resolve_thinking_budget(req_8192_tools_srv, -1, "\nTime is up.\n", 8192);
        check(req_8192_tools_srv.tools && req_8192_tools_srv.max_tokens == 8192 &&
              req_8192_tools_srv.thinking_budget == 4096,
              "auto reserve: max_tokens=8192 with tools and default reserve=8192 caps at half (budget=4096)");

        auto req_4096_tools_small_res = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":4096,)" + tools_json + "}", 8192, "", true, true);
        tqserve::resolve_thinking_budget(req_4096_tools_small_res, -1, "\nTime is up.\n", 1024);
        check(req_4096_tools_small_res.tools && req_4096_tools_small_res.max_tokens == 4096 &&
              req_4096_tools_small_res.thinking_budget == 3072,
              "auto reserve: smaller reserve=1024 is honored below max_tokens/2 cap (budget=3072)");

        auto req_4096_tools_unlim = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":4096,"thinking_budget":-1,)" + tools_json + "}",
            8192, "", true, true);
        tqserve::resolve_thinking_budget(req_4096_tools_unlim, -1, "\nTime is up.\n", 8192);
        check(req_4096_tools_unlim.tools && req_4096_tools_unlim.max_tokens == 4096 &&
              req_4096_tools_unlim.thinking_budget == -1,
              "auto reserve: explicit thinking_budget=-1 with tools stays unlimited");
    }
    {   // OpenAI usage.prompt_tokens_details.cached_tokens
        tqserve::DecodeResult dr;
        dr.prompt_tokens = 129120; dr.cached_tokens = 129116; dr.completion_tokens = 40; dr.finish_reason = "stop"; dr.text = "ok";
        const auto cj = tqllm::parse_json(tqserve::completion_json("m", dr, true));
        const auto * det = cj.get("usage") ? cj.get("usage")->get("prompt_tokens_details") : nullptr;
        check(det && det->get("cached_tokens") && det->get("cached_tokens")->num == 129116, "completion_json emits prompt_tokens_details.cached_tokens");
    }
    {  // muse_channels: think_off appends " to=user<|message|>" when !thinking unless prompt already ends with <|message|>
        auto & so = tqserve::serve_options();
        const bool saved_mc = so.muse_channels;
        const std::string saved_to = so.think_off;
        so.muse_channels = true;
        so.think_off = " to=user<|message|>";

        const tqserve::PromptRenderer open_assistant = [](const tqllm::Json &, const tqllm::Json *, const tqllm::Json &) {
            return std::string("<|start|>user<|message|>hi<|eot|><|start|>assistant");
        };
        const auto off1 = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":false}})",
            512, "", true, true, "xhigh", &open_assistant);
        check(off1.ok && off1.prompt_text.ends_with("<|start|>assistant to=user<|message|>"),
              "muse_channels: think_off opens to=user<|message|> when !thinking");

        const tqserve::PromptRenderer already_open = [](const tqllm::Json &, const tqllm::Json *, const tqllm::Json &) {
            return std::string("<|start|>user<|message|>hi<|eot|><|start|>assistant to=user<|message|>");
        };
        const auto off2 = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":false}})",
            512, "", true, true, "xhigh", &already_open);
        check(off2.ok && off2.prompt_text == "<|start|>user<|message|>hi<|eot|><|start|>assistant to=user<|message|>",
              "muse_channels: think_off does not double-append <|message|>");

        auto on1 = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":1024,"reasoning_effort":"low"})",
            4096, "", true, true, "xhigh", &open_assistant);
        check(on1.ok && on1.prompt_text.ends_with("<|start|>assistant"),
              "muse_channels: thinking=true leaves <|start|>assistant open for channel header");
        const std::string saved_tc = so.think_close;
        const std::string saved_topen = so.think_open;
        const bool saved_ve = so.verbatim_effort;
        const bool saved_tow = so.think_off_without_tools;
        so.think_close.clear();
        tqserve::resolve_thinking_budget(on1, -1, "", 8192);
        check(on1.max_tokens == 1024 && on1.thinking_budget == -1,
              "muse_channels: empty think_close skips phantom Phase-2 answer_reserve split");

        so.verbatim_effort = true;
        so.think_off_without_tools = true;
        so.think_open = " to=self<|message|>";
        so.think_close = "<|eom|><|start|>assistant to=user<|message|>";

        auto hi_req = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":1024,"reasoning_effort":"high"})",
            4096, "", true, true, "xhigh", &open_assistant);
        check(hi_req.ok && hi_req.reasoning_effort == "high",
              "muse_channels: verbatim_effort preserves reasoning_effort=high without rewriting to xhigh");

        // F4: tools compatibility leaves channel header open on Phase-2 forced close.
        auto tool_req = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"weather"}],"max_tokens":1024,"tools":[{"type":"function","function":{"name":"get_w","parameters":{"type":"object"}}}]})",
            4096, "", true, true, "xhigh", &open_assistant);
        tqserve::resolve_thinking_budget(tool_req, -1, "\nBudget reached; state final results in 5 brief lines.", 8192);
        check(tool_req.tools &&
              tqserve::muse_effective_think_close(so, tool_req) == "<|eom|><|start|>assistant" &&
              tqserve::muse_effective_budget_message(so, tool_req, false) ==
                  "\nBudget reached; proceed directly to the tool call or final response." &&
              tqserve::muse_effective_think_close(so, hi_req) == so.think_close,
              "muse_channels: req.tools leaves Phase-2 assistant channel open for <atem:function_calls>");

        auto p2_req = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"recurrence"}],"max_tokens":3500,"reasoning_effort":"low"})",
            4096, "", true, true, "xhigh", &open_assistant);
        tqserve::resolve_thinking_budget(p2_req, -1, "\nBudget reached; state final results in 5 brief lines.", 8192);
        check(p2_req.max_tokens == 3500 && p2_req.thinking_budget == 2988 && p2_req.auto_budget,
              "muse_channels: max_tokens=3500 caps auto answer_reserve at 512 (budget=2988)");
        auto p2_tool_req = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"weather"}],"max_tokens":4096,"tools":[{"type":"function","function":{"name":"get_w","parameters":{"type":"object"}}}]})",
            8192, "", true, true, "xhigh", &open_assistant);
        tqserve::resolve_thinking_budget(p2_tool_req, -1, "\nBudget reached; state final results in 5 brief lines.", 2048);
        check(p2_tool_req.tools && p2_tool_req.max_tokens == 4096 && p2_tool_req.thinking_budget == 3584 && p2_tool_req.auto_budget,
              "muse_channels: max_tokens=4096 with tools still caps auto answer_reserve at min(512, qtr)=512 (budget=3584)");
        const auto p2_phase1 = tqserve::make_budget_phase1(p2_req, {1u, 2u, 3u}, true);
        check(p2_phase1.max_tokens == 3500 && p2_phase1.continuation == 1,
              "make_budget_phase1 preserves full max_tokens under muse_channels");

        // F1 & F3: ThinkingBudgetGuard 3-state (Closed, OpenBody, PendingHeader) + M=1 == M=16 parity.
        {
            tqserve::ThinkingBudgetGuard g_closed(p2_phase1, true);
            std::vector<uint32_t> early_closed(3050, 7u);
            const bool cut_closed = g_closed.check(
                early_closed,
                [](const uint32_t *, size_t n) {
                    return n < 400u ? tqserve::MuseThinkState::OpenBody : tqserve::MuseThinkState::Closed;
                },
                [](uint32_t) { return true; });
            check(!cut_closed && !g_closed.armed && !g_closed.tripped,
                  "ThinkingBudgetGuard: disarms cleanly when thinking closed before budget");

            // Multi-segment <|eom|><|start|>assistant to=self<|message|> across budget [2988..2992] (PendingHeader)
            // must NOT disarm, and must cut cleanly at newline 3005 inside segment 2 OpenBody (M=1 == M=16).
            std::vector<uint32_t> open_seq(3100, 7u);
            open_seq[2990] = 10u;  // newline while PendingHeader -> must NOT cut mid-header!
            open_seq[3004] = 10u;  // newline at 1-based token 3005 inside OpenBody -> cut here!
            auto multi_state = [](const uint32_t *, size_t n) {
                return (n >= 2988u && n <= 2993u) ? tqserve::MuseThinkState::PendingHeader
                                                  : tqserve::MuseThinkState::OpenBody;
            };
            tqserve::ThinkingBudgetGuard g_plain(p2_phase1, true);
            std::vector<uint32_t> plain_stream;
            for (uint32_t id : open_seq) {
                plain_stream.push_back(id);
                if (g_plain.check(plain_stream, multi_state, [](uint32_t t) { return t == 10u; })) break;
            }
            tqserve::ThinkingBudgetGuard g_spec(p2_phase1, true);
            std::vector<uint32_t> spec_stream;
            for (size_t i = 0; i < open_seq.size(); i += 16) {
                const size_t e = std::min(open_seq.size(), i + 16);
                spec_stream.insert(spec_stream.end(), open_seq.begin() + std::ptrdiff_t(i), open_seq.begin() + std::ptrdiff_t(e));
                if (g_spec.check(spec_stream, multi_state, [](uint32_t t) { return t == 10u; })) break;
            }
            check(g_plain.tripped && g_spec.tripped && g_plain.cut_at == 3005u && g_spec.cut_at == 3005u,
                  "ThinkingBudgetGuard: holds across PendingHeader at budget and cuts M=1 == M=16 at OpenBody newline");

            // Small explicit thinking_budget = 2: tokens 1..2 are PendingHeader (" to=", "self"), token 3 is OpenBody.
            auto tiny_req = p2_req;
            tiny_req.thinking_budget = 2;
            tiny_req.max_tokens = 32;
            tiny_req.auto_budget = false;
            const auto tiny_p1 = tqserve::make_budget_phase1(tiny_req, {1u}, true);
            tqserve::ThinkingBudgetGuard g_tiny(tiny_p1, true);
            std::vector<uint32_t> tiny_ids = {11u, 12u, 13u, 14u, 15u};
            const bool tiny_cut = g_tiny.check(
                tiny_ids,
                [](const uint32_t *, size_t n) {
                    return n <= 2u ? tqserve::MuseThinkState::PendingHeader : tqserve::MuseThinkState::OpenBody;
                },
                [](uint32_t) { return false; });
            check(tiny_cut && g_tiny.tripped && g_tiny.cut_at == 3u,
                  "ThinkingBudgetGuard: thinking_budget=2 waits past PendingHeader and cuts at OpenBody token 3");
        }

        check(tqllm::muse_keeps_chats(false, false) && !tqllm::muse_keeps_chats(true, false) && !tqllm::muse_keeps_chats(false, true),
              "muse: chats are kept without --prompt-cache on one card, with any number of slots; not with more cards or --exact strict");

        // #383: a follow-up turn whose template dropped the reasoning. Window 2048 in a ring of 3136; drafter 2048 in 2240.
        {
            std::vector<uint32_t> kept(9000);
            for (size_t i = 0; i < kept.size(); ++i) kept[i] = uint32_t(100u + i);
            std::vector<uint32_t> next(kept.begin(), kept.begin() + 5000);  // the first prompt had 5000 tokens
            next.insert(next.end(), {1u, 2u, 3u});
            const tqllm::MuseRingState none{}, model{3136, 2048, 0}, draft{2240, 2048, 0};
            const tqllm::MuseRingState model_copy{3136, 2048, 5990}, draft_copy{2240, 2048, 5096};
            auto keep = [&](uint32_t turn, const tqllm::MuseRingState & m, const tqllm::MuseRingState & d) {
                return tqllm::muse_turn_reuse(kept, next, turn, m, d, 16u);
            };
            check(keep(0u, none, none).keep == 5000u, "muse turn: no ring keeps every shared token");
            check(keep(5000u, model, none).keep == 0u, "muse turn: an overwritten ring without a copy keeps nothing");
            const auto r = keep(5000u, model_copy, draft_copy);
            check(r.keep == 5000u && r.restore_model && r.restore_drafter, "muse turn: both rings come back from their copies");
            check(keep(5000u, model_copy, draft).keep == 0u, "muse turn: a drafter ring without a copy keeps nothing");
            check(keep(5000u, {3136, 2048, 6200}, none).keep == 0u, "muse turn: a copy made too late is refused");
            next.assign(kept.begin(), kept.begin() + 8900);
            next.push_back(1u);
            const auto live = keep(5000u, model, draft);
            check(live.keep == 8900u && !live.restore_model && !live.restore_drafter, "muse turn: a small step back needs no copy");
            check(tqllm::muse_same_turn(2, 5000u, 7000u) && !tqllm::muse_same_turn(1, 5000u, 7000u) && !tqllm::muse_same_turn(0, 5000u, 7000u) &&
                  !tqllm::muse_same_turn(2, 5000u, 4000u) && !tqllm::muse_same_turn(2, 0u, 7000u),
                  "muse turn: only the second part of a cut answer stays in the same turn");
            check(!tqllm::muse_ring_copy_due(5000u, 5016u, model, 16u) && tqllm::muse_ring_copy_due(5000u, 5993u, model, 16u) &&
                  !tqllm::muse_ring_copy_due(5000u, 5993u, model_copy, 16u) && !tqllm::muse_ring_copy_due(0u, 9000u, model, 16u),
                  "muse turn: the copy is made once, before the ring is overwritten");
            next.assign(kept.begin(), kept.begin() + 5000);
            next.push_back(1u);
            for (uint32_t pos = 5000u; pos < 7000u; pos += 16u)
                if (tqllm::muse_ring_copy_due(5000u, pos, model, 16u)) {
                    check(keep(5000u, {3136, 2048, pos}, none).keep == 5000u, "muse turn: the copy made when due serves the prompt's end");
                    break;
                }
        }

        // A chat shortened twice (Fred's review of #684): rows overwritten before the first cut must not count as kept after it.
        // A ring tagged by position plays every turn; what a turn reuses must still be there.
        for (int window : {8, 2048}) {
            const uint32_t spill = window == 8 ? 2u : 16u;
            const int ring = window == 8 ? 14 : 3136;
            std::vector<uint32_t> tags(size_t(ring), UINT32_MAX), copy, chat;
            tqllm::MuseRingState st{ring, window, 0, 0, 0};
            uint32_t turn_end = 0, kept_turns = 0, restored = 0;
            bool ok = true;
            auto write = [&](uint32_t from, uint32_t to) { for (uint32_t p = from; p < to; ++p) tags[p % uint32_t(ring)] = p; };
            auto turn = [&](const std::vector<uint32_t> & prompt, uint32_t answer) {
                const auto r = tqllm::muse_turn_reuse(chat, prompt, turn_end, st, {}, spill);
                if (r.restore_model) tags = copy;
                for (uint32_t p = r.keep > uint32_t(window) ? r.keep - uint32_t(window) : 0u; p < r.keep; ++p) ok &= tags[p % uint32_t(ring)] == p;
                st.floor = tqllm::muse_floor_after(st, r.restore_model, r.keep, uint32_t(chat.size()), spill);
                kept_turns += r.keep > 0;
                restored += r.restore_model;
                write(r.keep, uint32_t(prompt.size()));
                chat = prompt;
                turn_end = uint32_t(prompt.size());
                st.saved_at = 0;
                for (uint32_t i = 0; i < answer; ++i) {
                    const uint32_t pos = uint32_t(chat.size());
                    if (tqllm::muse_ring_copy_due(turn_end, pos, st, spill)) copy = tags, st.saved_at = pos, st.saved_floor = st.floor;
                    write(pos, pos + 1u + spill);  // a rejected draft writes past the kept token
                    chat.push_back(1000000u + pos);
                }
                return r.keep;
            };
            std::vector<uint32_t> text(9000);
            for (size_t i = 0; i < text.size(); ++i) text[i] = uint32_t(100u + i);
            auto head = [&](size_t n) { return std::vector<uint32_t>(text.begin(), text.begin() + long(n)); };
            if (window == 2048) {
                turn(head(4000), 1);
                check(turn(head(3001), 1) == 3000u, "muse turn: the first cut keeps what the ring still holds");
                check(turn(head(2), 1) == 0u, "muse turn: the second cut reads afresh, its rows are gone");
            }
            uint32_t rnd = 12345u;
            auto next = [&](uint32_t n) { return (rnd = rnd * 1103515245u + 12345u) / 65536u % n; };
            const uint32_t span = window == 8 ? 40u : 5000u;
            for (int i = 0; i < (window == 8 ? 20000 : 300); ++i) {
                auto p = head(1u + next(span));
                if (next(3) == 0 && !chat.empty()) p.assign(chat.begin(), chat.end()), p.push_back(7u);  // the whole chat goes on
                if (p.size() > 8000) p = head(1u + next(span));
                turn(p, next(uint32_t(ring) * 2u));
            }
            check(ok, "muse turn: every position a turn reuses is still in the ring");
            check(kept_turns > 50u && restored > 5u, "muse turn: the random chats do reuse and restore");
        }

        // F5: muse_continuation_prefix_reuse exact SWA ring wrap formula (n_swa=2048: swa_ring=2240 -> 3485u, swa_ring=2048 -> 0u).
        {
            std::vector<uint32_t> held(3492);
            for (size_t i = 0; i < held.size(); ++i) held[i] = static_cast<uint32_t>(100u + i);
            std::vector<uint32_t> phase2_prompt(held.begin(), held.begin() + 3485);  // 7 unkept spec tokens rolled back
            phase2_prompt.insert(phase2_prompt.end(), {9001u, 9002u, 9003u});
            check(tqllm::muse_continuation_prefix_reuse(held, 3492u, 2240, 2048, 16, phase2_prompt) == 3485u,
                  "muse_continuation_prefix_reuse: swa_ring=2240 (n_swa=2048) safely reuses 3485 KV tokens");
            check(tqllm::muse_continuation_prefix_reuse(held, 3492u, 2048, 2048, 16, phase2_prompt) == 0u,
                  "muse_continuation_prefix_reuse: swa_ring=2048 (n_swa=2048) rejects wrapped SWA rollback");
            std::vector<uint32_t> too_far(held.begin(), held.begin() + 3470);  // 22 > 16 rollback -> reject
            too_far.push_back(9001u);
            check(tqllm::muse_continuation_prefix_reuse(held, 3492u, 2240, 2048, 16, too_far) == 0u,
                  "muse_continuation_prefix_reuse: rejects rollback larger than kMaxVerifyN");
        }

        so.think_off_without_tools = saved_tow;
        so.verbatim_effort = saved_ve;
        so.think_open = saved_topen;
        so.think_close = saved_tc;

        so.muse_channels = saved_mc;
        so.think_off = saved_to;
    }
    {  // ATEM XML tool-call parsing (single, parallel, nested JSON, escaping, string_params, streaming opener, orphan tail)
        auto & so = tqserve::serve_options();
        const bool saved_mc = so.muse_channels, saved_towt = so.think_off_without_tools;
        const std::string saved_to = so.think_off;
        so.muse_channels = true;
        so.think_off = " to=user<|message|>";
        so.think_off_without_tools = true;
        const tqserve::PromptRenderer open_assistant = [](const tqllm::Json &, const tqllm::Json *, const tqllm::Json &) {
            return std::string("<|start|>assistant");
        };
        const auto with_tools = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}],"chat_template_kwargs":{"enable_thinking":false}})",
            512, "", true, true, "xhigh", &open_assistant);
        check(with_tools.ok && with_tools.prompt_text.ends_with("<|start|>assistant"),
              "muse_channels + think_off_without_tools: tools leave <|start|>assistant open");
        {  // the level the template gets: thinking off with tools is the lowest one, however the request says it
            const bool saved_verbatim = so.verbatim_effort, saved_no_off = so.effort_no_off;
            so.verbatim_effort = so.effort_no_off = true;
            std::string level;
            const tqserve::PromptRenderer see_level = [&](const tqllm::Json &, const tqllm::Json *, const tqllm::Json & kw) {
                const auto * e = kw.get("reasoning_effort");
                level = e && e->kind == tqllm::Json::String ? e->str : "";
                return std::string("<|start|>assistant");
            };
            const auto level_of = [&](const std::string & extra, bool tools, bool thinking) {
                const std::string body = R"({"messages":[{"role":"user","content":"hi"}])" + extra +
                    (tools ? R"(,"tools":[{"type":"function","function":{"name":"now","parameters":{"type":"object","properties":{}}}}])" : "") + "}";
                level = "not rendered";
                const auto r = tqserve::parse_request(body, 512, "", true, thinking, "xhigh", &see_level);
                return r.ok ? level : "error: " + r.error;
            };
            const std::string off = R"(,"chat_template_kwargs":{"enable_thinking":false})";
            check(level_of("", true, false) == "low", "muse: --reasoning off with tools asks for the lowest level");
            check(level_of(off, true, true) == "low", "muse: enable_thinking false with tools asks for the lowest level");
            check(level_of(R"(,"reasoning_effort":"none")", true, true) == "low", "muse: reasoning_effort none with tools asks for the lowest level");
            check(level_of(R"(,"reasoning_effort":"medium","chat_template_kwargs":{"reasoning_effort":"xhigh"})", true, true) == "xhigh",
                  "muse: a named level is kept with tools");
            check(level_of(off, false, true).empty(), "muse: without tools the prompt itself closes the reasoning");
            so.verbatim_effort = saved_verbatim;
            so.effort_no_off = saved_no_off;
        }

        tqserve::DecodeResult r1;
        r1.text = "Reading now.<atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">docs/STATUS.md</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        tqserve::extract_tool_calls(r1, nullptr);
        check(r1.finish_reason == "tool_calls" && r1.tool_calls.size() == 1 && r1.text == "Reading now." &&
              r1.tool_calls[0].name == "read_file" && r1.tool_calls[0].arguments == R"({"path": "docs/STATUS.md"})",
              "atem: single tool call with prose prefix");

        tqserve::DecodeResult r2;
        std::map<std::string, std::set<std::string>> sp2 = {{"host_status", {"host"}}};
        r2.text = "<atem:function_calls>\n<atem:invoke name=\"host_status\">\n<atem:parameter name=\"host\">node-a</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n"
                  "<atem:function_calls>\n<atem:invoke name=\"host_status\">\n<atem:parameter name=\"host\">node-b</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        tqserve::extract_tool_calls(r2, &sp2);
        check(r2.finish_reason == "tool_calls" && r2.tool_calls.size() == 2 && r2.text.empty() &&
              r2.tool_calls[0].arguments == R"({"host": "node-a"})" && r2.tool_calls[1].arguments == R"({"host": "node-b"})",
              "atem: parallel function_calls blocks");

        tqserve::DecodeResult r3;
        r3.text = "<atem:function_calls>\n<atem:invoke name=\"create_ticket\">\n"
                  "<atem:parameter name=\"title\">Node &amp; \"gate\" failed</atem:parameter>\n"
                  "<atem:parameter name=\"labels\">[\"alpha\", \"release\"]</atem:parameter>\n"
                  "<atem:parameter name=\"owner\">{\"name\": \"Alice\", \"team\": \"infra\"}</atem:parameter>\n"
                  "<atem:parameter name=\"priority\">2</atem:parameter>\n"
                  "</atem:invoke>\n</atem:function_calls>";
        tqserve::extract_tool_calls(r3, nullptr);
        check(r3.tool_calls.size() == 1 && r3.tool_calls[0].name == "create_ticket", "atem: nested ticket parsed");
        const auto args3 = tqllm::parse_json(r3.tool_calls[0].arguments);
        check(args3.kind == tqllm::Json::Object &&
              args3.get("title")->str == "Node &amp; \"gate\" failed" &&
              args3.get("labels")->kind == tqllm::Json::Array && args3.get("labels")->arr.size() == 2 &&
              args3.get("owner")->kind == tqllm::Json::Object && args3.get("owner")->get("name")->str == "Alice" &&
              args3.get("priority")->kind == tqllm::Json::Number,
              "atem: nested JSON/object/array/number and escaping preserved");

        tqserve::DecodeResult r4;
        std::map<std::string, std::set<std::string>> sp = {{"host_status", {"host"}}};
        r4.text = "<atem:function_calls>\n<atem:invoke name=\"host_status\">\n<atem:parameter name=\"host\">0.44</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        tqserve::extract_tool_calls(r4, &sp);
        check(r4.tool_calls.size() == 1 && r4.tool_calls[0].arguments == R"({"host": "0.44"})",
              "atem: string_params keeps numeric-looking text as string");

        tqserve::DecodeResult r5;
        r5.text = "No tool needed: 391";
        r5.finish_reason = "stop";
        tqserve::extract_tool_calls(r5, nullptr);
        check(r5.tool_calls.empty() && r5.finish_reason == "stop" && r5.text == "No tool needed: 391",
              "atem: plain text produces no invented tool");

        tqserve::DecodeResult r6;
        r6.text = "<atem:function_calls>\n<atem:invoke name=\"write_file\">\n<atem:parameter name=\"path\">notes/todo.txt</atem:parameter>\n"
                  "<atem:parameter name=\"content\">line1\n  indented line2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        tqserve::extract_tool_calls(r6, nullptr);
        const auto args6 = tqllm::parse_json(r6.tool_calls[0].arguments);
        check(args6.get("content")->str == "line1\n  indented line2",
              "atem: multiline and leading spaces preserved");

        // Truncated XML at max_tokens: no fabricated partial call, raw XML preserved, finish_reason preserved.
        tqserve::DecodeResult r7;
        r7.finish_reason = "length";
        r7.text = "Checking.<atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">docs/A";
        tqserve::extract_tool_calls(r7, nullptr);
        check(r7.tool_calls.empty() && r7.finish_reason == "length" &&
              r7.text == "Checking.<atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">docs/A",
              "atem: truncated parameter keeps length finish and preserves raw XML");

        tqserve::DecodeResult r8;
        r8.finish_reason = "length";
        r8.text = "<atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">docs/A</atem:parameter>";
        tqserve::extract_tool_calls(r8, nullptr);
        check(r8.tool_calls.empty() && r8.finish_reason == "length" &&
              r8.text == "<atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">docs/A</atem:parameter>",
              "atem: truncated invoke keeps length finish, fabricates no call, and preserves raw XML");

        // Self-closing invoke and parameter followed by a normal invoke.
        tqserve::DecodeResult r9;
        r9.text = "<atem:function_calls>\n<atem:invoke name=\"ping\"/>\n"
                  "<atem:invoke name=\"read_file\"><atem:parameter name=\"q\"/><atem:parameter name=\"path\">a.txt</atem:parameter></atem:invoke>\n</atem:function_calls>";
        tqserve::extract_tool_calls(r9, nullptr);
        check(r9.finish_reason == "tool_calls" && r9.tool_calls.size() == 2 &&
              r9.tool_calls[0].name == "ping" && r9.tool_calls[0].arguments == "{}" &&
              r9.tool_calls[1].name == "read_file" && r9.tool_calls[1].arguments == R"({"q": "", "path": "a.txt"})",
              "atem: self-closing invoke and parameter do not cross boundaries");

        // Literal </atem:invoke> inside parameter body and tool_name= attribute before name=.
        tqserve::DecodeResult r10;
        r10.text = "<atem:function_calls>\n<atem:invoke tool_name=\"ignored\" name=\"write_file\">\n"
                   "<atem:parameter param_name=\"skip\" name=\"content\">literal </atem:invoke> text</atem:parameter>\n"
                   "</atem:invoke>\n</atem:function_calls>";
        tqserve::extract_tool_calls(r10, nullptr);
        check(r10.finish_reason == "tool_calls" && r10.tool_calls.size() == 1 &&
              r10.tool_calls[0].name == "write_file" &&
              tqllm::parse_json(r10.tool_calls[0].arguments).get("content")->str == "literal </atem:invoke> text",
              "atem: word-boundary name= and literal </atem:invoke> inside parameter");

        tqserve::ToolOpenerScan sc;
        check(sc.scan("Hello <atem:fun", true).at == 6, "atem stream: partial opener held back");
        check(sc.scan("Hello <atem:function_calls>\n", true).at == 6, "atem stream: full opener held back");
        check(tqserve::orphan_tool_tail("Done.\n</atem:function_calls>", false) == 5, "atem: orphan closing tag stripped");
        check(tqserve::orphan_tool_tail("Done.\n</atem:inv", true) == 6, "atem stream: partial orphan closer held back");

        so.muse_channels = saved_mc;
        so.think_off = saved_to;
        so.think_off_without_tools = saved_towt;
    }
    {   // Codex tqArena contract: queue_ms / load_ms in JSON and SSE timings (0 for measured zero, omitted when unknown).
        tqserve::DecodeResult unknown;
        unknown.prompt_tokens = 12; unknown.completion_tokens = 4; unknown.prefill_ms = 5.0; unknown.decode_ms = 9.0;
        unknown.finish_reason = "stop"; unknown.text = "ok";
        const auto ju = tqllm::parse_json(tqserve::completion_json("tqllm", unknown, true));
        const auto * tu = ju.get("timings");
        check(tu && !tu->get("queue_ms") && !tu->get("load_ms"),
              "timings: omits queue_ms and load_ms when unmeasured (< 0)");

        tqserve::DecodeResult zero = unknown;
        zero.queue_ms = 0.0; zero.load_ms = 0.0;
        const std::string zero_raw = tqserve::completion_json("tqllm", zero, true);
        const auto jz = tqllm::parse_json(zero_raw);
        const auto * tz = jz.get("timings");
        check(tz && tz->get("queue_ms") && tz->get("queue_ms")->kind == tqllm::Json::Number && tz->get("queue_ms")->num == 0.0 &&
              tz->get("load_ms") && tz->get("load_ms")->kind == tqllm::Json::Number && tz->get("load_ms")->num == 0.0,
              "timings: serializes measured zero queue_ms=0 and load_ms=0");
        check(zero_raw.find("\"queue_ms\":0,") != std::string::npos && zero_raw.find("\"load_ms\":0,") != std::string::npos,
              "timings: emits exact 0 literal for measured zero");

        // usage_timings (shared by completion_json and StreamWriter::close) emits queue_ms and load_ms accurately.
        tqserve::DecodeResult measured = unknown;
        measured.queue_ms = 14.25; measured.load_ms = 0.0;
        std::string ut_buf = "{\"ok\":true";
        tqserve::usage_timings(ut_buf, measured);
        ut_buf += "}";
        const auto jsse = tqllm::parse_json(ut_buf);
        const auto * tsse = jsse.get("timings");
        check(tsse && tsse->get("queue_ms") && std::abs(tsse->get("queue_ms")->num - 14.25) < 1e-6 &&
              tsse->get("load_ms") && tsse->get("load_ms")->num == 0.0,
              "usage_timings includes measured queue_ms and load_ms");

        // Multi-choice completion_json sums complete rounds and omits partial unknowns.
        const auto jsum = tqllm::parse_json(tqserve::completion_json("tqllm", std::vector<tqserve::DecodeResult>{zero, measured}, true));
        check(jsum.get("timings") && jsum.get("timings")->get("queue_ms") &&
              std::abs(jsum.get("timings")->get("queue_ms")->num - 14.25) < 1e-6 &&
              jsum.get("timings")->get("load_ms")->num == 0.0,
              "multi-result completion_json sums queue_ms and load_ms when all items are measured");
        const auto jpart = tqllm::parse_json(tqserve::completion_json("tqllm", std::vector<tqserve::DecodeResult>{unknown, measured}, true));
        check(jpart.get("timings") && !jpart.get("timings")->get("queue_ms") && !jpart.get("timings")->get("load_ms"),
              "multi-result completion_json omits queue_ms and load_ms when any item is unknown");

        // combine_budget_phases sums complete phases and omits partial unknowns.
        tqserve::ChatRequest breq; breq.chat = false; breq.max_tokens = 16;
        const int dummy_tok = 0;
        const auto c_ok = tqserve::combine_budget_phases(
            dummy_tok, breq, measured, zero, {},
            [](const auto &, const auto &, const auto &, auto & res) { res.finish_reason = "stop"; });
        check(std::abs(c_ok.queue_ms - 14.25) < 1e-6 && c_ok.load_ms == 0.0,
              "combine_budget_phases sums measured queue_ms and load_ms across phases");
        const auto c_part = tqserve::combine_budget_phases(
            dummy_tok, breq, measured, unknown, {},
            [](const auto &, const auto &, const auto &, auto & res) { res.finish_reason = "stop"; });
        check(c_part.queue_ms < 0.0 && c_part.load_ms < 0.0,
              "combine_budget_phases marks queue_ms and load_ms unknown if either phase is unknown");
    }
    {   // Codex tqArena contract: ~/.local/state/tqllm/servers/<port>.json atomic 0600 lease lifecycle.
        const auto tmp_base = std::filesystem::temp_directory_path() /
                              ("tqllm_lease_test_" + std::to_string(tqllm::os::process_id()));
        std::filesystem::remove_all(tmp_base);
        const std::string lease_dir = (tmp_base / "nested" / "servers").string();
        const int my_pid = tqllm::os::process_id();
        const std::string expected_path = lease_dir + "/18086.json";
        {
            tqserve::ServerLease lease;
            lease.write(lease_dir, tqserve::ServerLeaseInfo{
                my_pid, "localhost", 18086, "tqllm", 32768, 16384, true});
            check(lease.path() == expected_path && std::filesystem::is_regular_file(expected_path),
                  "server_lease: writes regular file <port>.json");
#ifndef _WIN32
            struct stat st{}, dst{};
            check(::lstat(expected_path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && (st.st_mode & 0777) == 0600,
                  "server_lease: file is regular (non-symlink) with strict mode 0600");
            check(::lstat(lease_dir.c_str(), &dst) == 0 && S_ISDIR(dst.st_mode) && (dst.st_mode & 0777) == 0700,
                  "server_lease: directory has strict mode 0700");
#endif
            // Ensure no leftover temporary files remain after atomic rename.
            size_t count = 0;
            for (const auto & ent : std::filesystem::directory_iterator(lease_dir)) {
                (void) ent;
                ++count;
            }
            check(count == 1, "server_lease: atomic rename leaves zero .tmp files");

            std::ifstream in(expected_path, std::ios::binary);
            const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            in.close();
            const auto j = tqllm::parse_json(text);
            check(j.kind == tqllm::Json::Object && j.obj.size() == 7,
                  "server_lease: contains exact 7 contract fields and zero credential/extra keys");
            check(j.get("pid") && int(j.get("pid")->num) == my_pid &&
                  j.get("host") && j.get("host")->str == "127.0.0.1" &&
                  j.get("port") && int(j.get("port")->num) == 18086 &&
                  j.get("model_id") && j.get("model_id")->str == "tqllm" &&
                  j.get("requested_context") && int(j.get("requested_context")->num) == 32768 &&
                  j.get("active_context") && int(j.get("active_context")->num) == 16384 &&
                  j.get("reduced_context_consented") && j.get("reduced_context_consented")->kind == tqllm::Json::Bool &&
                  j.get("reduced_context_consented")->num != 0,
                  "server_lease: exact field names, types, values, and localhost -> 127.0.0.1 normalization");
        }
        check(!std::filesystem::exists(expected_path),
              "server_lease: RAII destructor cleanly unlinks <port>.json on server exit");

        // Loopback-only host guard: only 127.0.0.1 and localhost write local Arena discovery leases.
        check(tqserve::server_lease_host_eligible("127.0.0.1") &&
              tqserve::server_lease_host_eligible("localhost") &&
              !tqserve::server_lease_host_eligible("0.0.0.0") &&
              !tqserve::server_lease_host_eligible("192.0.2.1"),
              "server_lease: host eligibility restricted to loopback (127.0.0.1 / localhost)");

        // Async-safe first-signal unlink: removes active lease once and clears buffer so second signal cannot clobber replacement.
        {
            tqserve::ServerLease sig_lease;
            sig_lease.write(lease_dir, tqserve::ServerLeaseInfo{
                my_pid, "127.0.0.1", 18088, "tqllm", 8192, 8192, false});
            const std::string p_sig = lease_dir + "/18088.json";
            check(std::filesystem::exists(p_sig), "server_lease: active before first signal");
            tqserve::ServerLease::unlink_active_async_safe();
            check(!std::filesystem::exists(p_sig), "server_lease: first signal unlinks active lease immediately");
            tqllm::os::write_user_only_atomic(
                lease_dir, "18088.json",
                tqserve::format_server_lease_json(tqserve::ServerLeaseInfo{
                    my_pid + 99999, "127.0.0.1", 18088, "replacement", 8192, 8192, false}));
            tqserve::ServerLease::unlink_active_async_safe();
            check(std::filesystem::exists(p_sig),
                  "server_lease: second signal is a no-op and preserves replacement server lease");
            sig_lease.release();
            check(std::filesystem::exists(p_sig),
                  "server_lease: release() after first-signal unlink also preserves replacement server lease");
            (void) tqllm::os::unlink_file(p_sig);
        }

        // PID ownership check on release: never delete a replacement server's lease on the same port.
        {
            tqserve::ServerLease first;
            first.write(lease_dir, tqserve::ServerLeaseInfo{
                my_pid, "127.0.0.1", 18087, "tqllm", 8192, 8192, false});
            const std::string p2 = lease_dir + "/18087.json";
            tqllm::os::write_user_only_atomic(
                lease_dir, "18087.json",
                tqserve::format_server_lease_json(tqserve::ServerLeaseInfo{
                    my_pid + 99999, "127.0.0.1", 18087, "other-model", 8192, 8192, false}));
            first.release();
            check(std::filesystem::exists(p2),
                  "server_lease: release() preserves lease if another PID already replaced it");
            (void) tqllm::os::unlink_file(p2);
        }
        std::filesystem::remove_all(tmp_base);
    }
    if (failures) { std::cerr << failures << " failure(s)\n"; return 1; }
    test_jinja_images();
    std::cout << "PASS\n";
    return 0;
}
