// /v1/responses and /v1/messages adapters: request -> chat-completions body, chat answer / chat SSE -> the other API.
#include "tools/serve/api_adapters.hpp"
#include "tools/serve/stream_heartbeat.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <string>
#include <vector>

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

using tqllm::Json;
static const Json * at(const Json & j, const char * k) { return j.kind == Json::Object ? j.get(k) : nullptr; }
static std::string s(const Json * j) { return j && j->kind == Json::String ? j->str : std::string("<none>"); }
static bool has(const std::string & hay, const std::string & needle) { return hay.find(needle) != std::string::npos; }

// what StreamWriter sends for an answer: role + content deltas, then the final chunk with tool calls / finish / usage
static std::vector<std::string> chat_chunks(bool tool) {
    std::vector<std::string> v = {
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"think\"},\"finish_reason\":null}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hel\"},\"finish_reason\":null}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"},\"finish_reason\":null}]}\n\n"};
    if (tool)
        v.push_back("data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_0\",\"type\":\"function\","
                    "\"function\":{\"name\":\"exec_command\",\"arguments\":\"{\\\"cmd\\\": \\\"python3 hello.py\\\"}\"}}]},"
                    "\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":7,\"total_tokens\":19}}\n\n");
    else
        v.push_back("data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],"
                    "\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":3,\"total_tokens\":15}}\n\n");
    v.push_back("data: [DONE]\n\n");
    return v;
}

static void test_paths() {
    CHECK(tqserve::api_for_path("/v1/responses") == tqserve::Api::Responses);
    CHECK(tqserve::api_for_path("/v1/messages") == tqserve::Api::Messages);
    CHECK(tqserve::api_for_path("/v1/chat/completions") == tqserve::Api::Chat);
    CHECK(tqserve::api_for_path("/v1/nope") == tqserve::Api::None);
}

static void test_responses_request() {
    // a Codex-shaped request: developer + user messages, a tool call and its output, function + unsupported tools
    const std::string body = R"({"model":"tqllm","stream":true,"instructions":"be brief",
      "input":[{"type":"message","role":"developer","content":[{"type":"input_text","text":"rules"}]},
               {"type":"message","role":"user","content":[{"type":"input_text","text":"make hello.py"}]},
               {"type":"reasoning","id":"rs_1","summary":[]},
               {"type":"function_call","call_id":"call_0","name":"exec_command","arguments":"{\"cmd\":\"ls\"}"},
               {"type":"function_call_output","call_id":"call_0","output":"hello.py"}],
      "tools":[{"type":"function","name":"exec_command","description":"run","parameters":{"type":"object"}},
               {"type":"web_search"},{"type":"namespace","name":"mcp__x","tools":[]}],
      "tool_choice":"auto","max_output_tokens":256,"reasoning":{"effort":"high"}})";
    std::string err;
    const std::string chat = tqserve::responses_to_chat(body, err);
    CHECK(err.empty());
    const Json c = tqllm::parse_json(chat);
    const auto * m = at(c, "messages");
    CHECK(m && m->arr.size() == 4);  // system (instructions + developer), user, assistant tool call, tool result
    if (m && m->arr.size() == 4) {
        CHECK(s(at(m->arr[0], "role")) == "system" && s(at(m->arr[0], "content")) == "be brief\n\nrules");
        CHECK(s(at(m->arr[1], "role")) == "user" && s(at(m->arr[1], "content")) == "make hello.py");
        CHECK(s(at(m->arr[2], "role")) == "assistant");
        const auto * tc = at(m->arr[2], "tool_calls");
        CHECK(tc && tc->arr.size() == 1 && s(at(tc->arr[0], "id")) == "call_0" && s(at(*at(tc->arr[0], "function"), "name")) == "exec_command");
        CHECK(s(at(m->arr[3], "role")) == "tool" && s(at(m->arr[3], "tool_call_id")) == "call_0" && s(at(m->arr[3], "content")) == "hello.py");
    }
    const auto * tools = at(c, "tools");
    CHECK(tools && tools->arr.size() == 1);  // web_search and namespace tools left out
    CHECK(at(c, "max_tokens") && at(c, "max_tokens")->num == 256);
    CHECK(s(at(c, "reasoning_effort")) == "high");
    CHECK(at(c, "stream") && at(c, "stream")->num != 0);
    CHECK(tqserve::responses_to_chat("{\"input\":\"hi\"}", err).find("\"user\"") != std::string::npos);
}

static void test_responses_answer() {
    const std::string chat = R"({"id":"x","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"Hello",
      "tool_calls":[{"id":"call_0","type":"function","function":{"name":"exec_command","arguments":"{\"cmd\":\"ls\"}"}}]},
      "finish_reason":"tool_calls"}],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}})";
    const Json r = tqllm::parse_json(tqserve::chat_to_responses(chat, "tqllm"));
    CHECK(s(at(r, "object")) == "response" && s(at(r, "status")) == "completed");
    const auto * out = at(r, "output");
    CHECK(out && out->arr.size() == 2);
    if (out && out->arr.size() == 2) {
        CHECK(s(at(out->arr[0], "type")) == "message" && s(at(at(out->arr[0], "content")->arr[0], "text")) == "Hello");
        CHECK(s(at(out->arr[1], "type")) == "function_call" && s(at(out->arr[1], "call_id")).rfind("call_", 0) == 0 &&
              s(at(out->arr[1], "call_id")) != "call_0" &&  // unique across the conversation, not per answer
              s(at(out->arr[1], "arguments")) == "{\"cmd\":\"ls\"}");
    }
    CHECK(at(*at(r, "usage"), "input_tokens")->num == 5 && at(*at(r, "usage"), "output_tokens")->num == 2);
}

static void test_responses_stream(bool tool) {
    std::string sent;
    tqserve::ResponsesSse sse("tqllm", [&](const std::string & x) { sent += x; return true; });
    CHECK(sse.begin());
    for (const auto & c : chat_chunks(tool)) CHECK(sse.feed(c));
    for (const char * e : {"event: response.created", "event: response.in_progress", "event: response.output_item.added",
                           "event: response.content_part.added", "event: response.output_text.delta", "event: response.output_text.done",
                           "event: response.output_item.done", "event: response.reasoning_summary_text.delta", "event: response.completed"})
        CHECK(has(sent, e));
    CHECK(has(sent, "\"delta\": \"Hel\"") && has(sent, "\"text\": \"Hello\""));
    CHECK(sent.find("event: response.completed") > sent.find("event: response.output_text.done"));
    CHECK(has(sent, "\"input_tokens\": 12"));
    if (tool) {
        CHECK(has(sent, "event: response.function_call_arguments.delta") && has(sent, "event: response.function_call_arguments.done"));
        CHECK(!has(sent, "\"call_id\": \"call_0\"") && has(sent, "\"arguments\": \"{\\\"cmd\\\": \\\"python3 hello.py\\\"}\""));
        // the completed response lists reasoning, message and the call, in order
        const auto done = sent.substr(sent.find("event: response.completed"));
        CHECK(done.find("\"type\": \"reasoning\"") < done.find("\"type\": \"message\"") &&
              done.find("\"type\": \"message\"") < done.find("\"type\": \"function_call\""));
    }
}

static void test_messages() {
    const std::string body = R"({"model":"tqllm","max_tokens":100,"system":[{"type":"text","text":"sys"}],"stream":false,
      "messages":[{"role":"user","content":"hi"},{"role":"system","content":"ctx"},
                  {"role":"assistant","content":[{"type":"text","text":"checking"},{"type":"tool_use","id":"toolu_call_0","name":"ls","input":{"p":"."}}]},
                  {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_call_0","content":"a.txt"}]}],
      "tools":[{"name":"ls","description":"list","input_schema":{"type":"object"}}],"tool_choice":{"type":"any"}})";
    std::string err;
    const Json c = tqllm::parse_json(tqserve::messages_to_chat(body, err));
    CHECK(err.empty());
    const auto * m = at(c, "messages");
    CHECK(m && m->arr.size() == 4);
    if (m && m->arr.size() == 4) {
        CHECK(s(at(m->arr[0], "role")) == "system" && s(at(m->arr[0], "content")) == "sys\n\nctx");  // inline system folded in
        CHECK(s(at(m->arr[1], "role")) == "user");
        const auto * tc = at(m->arr[2], "tool_calls");
        CHECK(tc && s(at(tc->arr[0], "id")) == "call_0");
        CHECK(s(at(m->arr[3], "role")) == "tool" && s(at(m->arr[3], "tool_call_id")) == "call_0" && s(at(m->arr[3], "content")) == "a.txt");
    }
    CHECK(s(at(c, "tool_choice")) == "required" && at(c, "tools")->arr.size() == 1);
    const std::string chat = R"({"choices":[{"index":0,"message":{"role":"assistant","content":"Hi","tool_calls":[{"id":"call_0","type":"function",
      "function":{"name":"ls","arguments":"{\"p\":\".\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":4,"completion_tokens":2}})";
    const Json a = tqllm::parse_json(tqserve::chat_to_messages(chat, "tqllm"));
    CHECK(s(at(a, "stop_reason")) == "tool_use" && at(a, "content")->arr.size() == 2);
    const std::string id1 = s(at(at(a, "content")->arr[1], "id"));
    CHECK(id1.rfind("toolu_call_", 0) == 0 && id1 != "toolu_call_0" && s(at(*at(at(a, "content")->arr[1], "input"), "p")) == ".");
    // two answers that both number their call call_0 must not repeat an id
    CHECK(s(at(at(tqllm::parse_json(tqserve::chat_to_messages(chat, "tqllm")), "content")->arr[1], "id")) != id1);
    std::string sent;
    tqserve::MessagesSse sse("tqllm", [&](const std::string & x) { sent += x; return true; });
    CHECK(sse.begin());
    for (const auto & ch : chat_chunks(true)) CHECK(sse.feed(ch));
    for (const char * e : {"event: message_start", "event: content_block_start", "\"text_delta\"",
                           "\"input_json_delta\"", "event: content_block_stop", "\"stop_reason\": \"tool_use\"", "event: message_stop"})
        CHECK(has(sent, e));
    CHECK(!has(sent, "\"stop_reason\": \"max_tokens\""));
    // a complete call in a reply that the token limit cut: the client sees the cut, whole and streamed
    std::string cut_chat = chat;
    cut_chat.replace(cut_chat.find("\"finish_reason\":\"tool_calls\""), 28, "\"finish_reason\":\"length\"");
    CHECK(s(at(tqllm::parse_json(tqserve::chat_to_messages(cut_chat, "tqllm")), "stop_reason")) == "max_tokens");
    // the streamed arguments are always one JSON object, like the input of the whole answer
    for (const std::string args : {R"({"city":"Paris")", R"({"n":01})", R"({"p": 1e400})", ""}) {
        std::string call = R"({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_0","type":"function","function":{"name":"ls","arguments":)", out;
        tqserve::jstr(call, args);
        call += R"(}}]},"finish_reason":null}]})";
        tqserve::MessagesSse one("tqllm", [&](const std::string & x) { out += x; return true; });
        CHECK(one.begin() && one.feed("data: " + call + "\n\n") &&
              one.feed("data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"length\"}]}\n\n"));
        const std::string want = args.empty() ? "{}" : args == R"({"p": 1e400})" ? args : "{\"_raw\": " + [&] { std::string q; tqserve::jstr(q, args); return q; }() + "}";
        std::string quoted;
        tqserve::jstr(quoted, want);
        CHECK(has(out, "\"partial_json\": " + quoted) && has(out, "\"stop_reason\": \"max_tokens\""));
    }
    CHECK(!has(sent, "thinking"));  // unsigned thinking blocks stall Anthropic clients
}

static void test_messages_tool_input() {
    auto check_reinjected = [](const std::string & block, const std::string & expected) {
        const auto id_at = block.find("\"toolu_");
        CHECK(id_at != std::string::npos);
        if (id_at == std::string::npos) return;
        const auto id_end = block.find('"', id_at + 1);
        CHECK(id_end != std::string::npos);
        if (id_end == std::string::npos) return;
        const std::string request = R"({"max_tokens":64,"messages":[{"role":"assistant","content":[)" + block +
                                    R"(]},{"role":"user","content":[{"type":"tool_result","tool_use_id":)" +
                                    block.substr(id_at, id_end - id_at + 1) + R"(,"content":"ok"}]}]})";
        std::string error;
        const std::string rewritten = tqserve::messages_to_chat(request, error);
        CHECK(error.empty() && !rewritten.empty());
        if (!error.empty() || rewritten.empty()) return;
        const Json response = tqllm::parse_json(rewritten);
        const auto *messages = at(response, "messages");
        CHECK(messages && messages->arr.size() == 2);
        if (!messages || messages->arr.size() != 2) return;
        const auto *calls = at(messages->arr[0], "tool_calls");
        CHECK(calls && calls->arr.size() == 1);
        if (!calls || calls->arr.size() != 1) return;
        const auto *function = at(calls->arr[0], "function");
        CHECK(function && s(at(*function, "arguments")) == expected);
        CHECK(s(at(messages->arr[1], "tool_call_id")) == s(at(calls->arr[0], "id")));
        CHECK(at(response, "max_tokens") && at(response, "max_tokens")->num == 64);
    };
    struct InputCase { const char * args; bool object; };
    for (const InputCase &c : {InputCase{R"({"id":1e400,"mode":"read"})", true},
                               InputCase{R"({"id":9007199254740993,"mode":"read"})", true},
                               InputCase{R"({"id":01,"mode":"read"})", false},
                               InputCase{R"({"mode":"read"},"extra":1)", false},
                               InputCase{R"(["read"])", false}}) {
        std::string chat = R"({"choices":[{"message":{"tool_calls":[{"id":"call_0","function":{"name":"lookup","arguments":)";
        tqserve::jstr(chat, c.args);
        chat += R"(}}]},"finish_reason":"tool_calls"}]})";
        const auto answer = tqserve::chat_to_messages(chat, "tqllm");
        std::string expected;
        if (c.object) expected = c.args;
        else {
            expected = "{\"_raw\": ";
            tqserve::jstr(expected, c.args);
            expected += "}";
        }
        CHECK(has(answer, "\"input\": " + expected));
        const std::string content_key = "\"content\": [";
        const auto block = answer.find(content_key), end = answer.rfind("], \"stop_reason\":");
        CHECK(block != std::string::npos && end != std::string::npos);
        if (block != std::string::npos && end != std::string::npos) {
            const auto start = block + content_key.size();
            check_reinjected(answer.substr(start, end - start), expected);
        }
    }
    check_reinjected(R"({"type":"tool_use","id":"toolu_test","name":"lookup","input":{"id":01,"mode":"read"}})",
                     R"({"_raw": "{\"id\":01,\"mode\":\"read\"}"})");
    check_reinjected(R"({"type":"tool_use","id":"toolu_test","name":"lookup","input":{"id":e}})",
                     R"({"_raw": "{\"id\":e}"})");
    check_reinjected(R"({"type":"tool_use","id":"toolu_test","name":"lookup","input":"x"})", R"("x")");
    check_reinjected(R"({"type":"tool_use","id":"toolu_test","name":"lookup","input":[1e400]})",
                     R"({"_raw": "[1e400]"})");
    std::string error;
    const auto rejected = tqserve::messages_to_chat(R"({"max_tokens":1e400,"messages":[{"role":"user","content":"Hi"}]})", error);
    CHECK(rejected.empty() && !error.empty());
}

// Heartbeats are real events of the stream's API (Hermes on /v1/responses drops a stream with no event for 12 s; SSE
// comments do not count), and none follow a finished Responses stream
static void test_heartbeat_events() {
    std::string sent;
    tqserve::ResponsesSse sse("tqllm", [&](const std::string & x) { sent += x; return true; });
    CHECK(sse.begin());
    sent.clear();
    CHECK(sse.heartbeat());
    CHECK(sent.rfind("event: response.in_progress\ndata: {\"type\": \"response.in_progress\"", 0) == 0);
    CHECK(has(sent, "\"sequence_number\": 2") && has(sent, "\"status\": \"in_progress\""));
    for (const auto & c : chat_chunks(true)) CHECK(sse.feed(c));
    sent.clear();
    CHECK(sse.heartbeat());
    CHECK(sent.empty());  // nothing after response.completed
    std::string ms;
    tqserve::MessagesSse msse("tqllm", [&](const std::string & x) { ms += x; return true; });
    CHECK(msse.begin());
    ms.clear();
    CHECK(msse.heartbeat());
    CHECK(ms == "event: ping\ndata: {\"type\": \"ping\"}\n\n");
}

// The heartbeat keeps going after the first token (a tool call's text is held back until the call is parsed, so a long
// call streams nothing; the old keep-alive stopped at the first token) and stays quiet while output flows
static void test_stream_heartbeat() {
    using namespace std::chrono;
    using Clock = steady_clock;
    // Sleeps may take far longer than asked (macOS stretches 15 ms to 75 ms for background jobs), so the checks measure
    // the silence before each beat instead of counting beats per time.
    const auto wait_for = [](const std::atomic<int> & n, int want) {
        for (const auto end = Clock::now() + seconds(10); n.load() < want && Clock::now() < end;)
            std::this_thread::sleep_for(milliseconds(10));
        return n.load() >= want;
    };
    constexpr milliseconds every(60);
    std::atomic<int> beats{0}, early{0};
    Clock::time_point last = Clock::now();  // last output or beat; guarded by hb.lock(), which a beat holds as well
    tqserve::StreamHeartbeat hb(every, [&] {
        const auto now = Clock::now();
        if (now - last < every) ++early;
        last = now;
        ++beats;
        return true;
    });
    for (int i = 0; i < 20; ++i) {  // tokens every 15 ms
        { std::lock_guard<std::mutex> lk(hb.lock()); last = Clock::now(); hb.wrote(); }
        std::this_thread::sleep_for(milliseconds(15));
    }
    CHECK(early.load() == 0);  // no beat while output flows
    CHECK(wait_for(beats, beats.load() + 3));  // quiet after output started: beats
    hb.stop();
    CHECK(early.load() == 0);
    const int at_stop = beats.load();
    std::this_thread::sleep_for(milliseconds(150));
    CHECK(beats.load() == at_stop);  // none after stop
    std::atomic<int> tries{0};
    tqserve::StreamHeartbeat gone(milliseconds(20), [&] { ++tries; return false; });  // client went away: stop beating
    CHECK(wait_for(tries, 1));
    std::this_thread::sleep_for(milliseconds(150));
    CHECK(tries.load() == 1);
}

static void test_messages_is_error_and_thinking_budget() {
    // tool_result with is_error=true must stay visible to the chat template, while is_error=false/absent stays plain
    const std::string err_body = R"({"model":"tqllm","max_tokens":128,
      "messages":[{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"sh","input":{"cmd":"false"}},
                                                 {"type":"tool_use","id":"toolu_2","name":"sh","input":{"cmd":"true"}},
                                                 {"type":"tool_use","id":"toolu_3","name":"sh","input":{"cmd":"fail"}}]},
                  {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","is_error":true,"content":"exit 1"},
                                            {"type":"tool_result","tool_use_id":"toolu_2","is_error":false,"content":"ok"},
                                            {"type":"tool_result","tool_use_id":"toolu_3","is_error":true,"content":""}]}]})";
    std::string err;
    const Json c = tqllm::parse_json(tqserve::messages_to_chat(err_body, err));
    CHECK(err.empty());
    const auto * m = at(c, "messages");
    CHECK(m && m->arr.size() == 4);
    if (m && m->arr.size() == 4) {
        CHECK(s(at(m->arr[1], "content")) == "[tool error] exit 1");
        CHECK(s(at(m->arr[2], "content")) == "ok");
        CHECK(s(at(m->arr[3], "content")) == "[tool error]");
    }

    // Anthropic thinking.budget_tokens on standard (non-MongrelKV) requests must enable thinking and forward the budget
    const std::string bud_body = R"({"model":"tqllm","max_tokens":256,
      "thinking":{"type":"enabled","budget_tokens":2048},
      "messages":[{"role":"user","content":"solve this"}]})";
    err.clear();
    const Json b = tqllm::parse_json(tqserve::messages_to_chat(bud_body, err));
    CHECK(err.empty());
    const auto * kw = at(b, "chat_template_kwargs");
    CHECK(kw && at(*kw, "enable_thinking") && at(*kw, "enable_thinking")->kind == Json::Bool && at(*kw, "enable_thinking")->num != 0);
    CHECK(at(b, "thinking_budget_tokens") && at(b, "thinking_budget_tokens")->num == 2048);

    // Adaptive thinking enables thinking without requiring a numeric budget
    err.clear();
    const Json adap = tqllm::parse_json(tqserve::messages_to_chat(
        R"({"model":"tqllm","max_tokens":64,"thinking":{"type":"adaptive"},"messages":[{"role":"user","content":"hi"}]})", err));
    CHECK(err.empty());
    const auto * akw = at(adap, "chat_template_kwargs");
    CHECK(akw && at(*akw, "enable_thinking") && at(*akw, "enable_thinking")->num != 0);
    CHECK(!at(adap, "thinking_budget_tokens"));

    // Invalid budget_tokens fails closed with a clear error
    for (const char * bad : {
             R"({"model":"tqllm","max_tokens":64,"thinking":{"type":"enabled","budget_tokens":-1},"messages":[{"role":"user","content":"hi"}]})",
             R"({"model":"tqllm","max_tokens":64,"thinking":{"type":"enabled","budget_tokens":1.5},"messages":[{"role":"user","content":"hi"}]})",
             R"({"model":"tqllm","max_tokens":64,"thinking":{"type":"enabled","budget_tokens":"1024"},"messages":[{"role":"user","content":"hi"}]})"}) {
        err.clear();
        const std::string out = tqserve::messages_to_chat(bad, err);
        CHECK(out.empty() && !err.empty());
    }
}

int main() {
    test_paths();
    test_responses_request();
    test_responses_answer();
    test_responses_stream(false);
    test_responses_stream(true);
    test_messages();
    test_messages_tool_input();
    test_messages_is_error_and_thinking_budget();
    test_heartbeat_events();
    test_stream_heartbeat();
    if (failures) { std::printf("%d failure(s)\n", failures); return 1; }
    std::printf("api_adapters: PASS\n");
    return 0;
}
