// extract_tool_calls(): parallel calls in one turn (Qwen early-access model / Qwen4 emit several <function=...> blocks),
// JSON-typed and string parameters, text before the first call kept, no calls -> text unchanged.
#include "session.hpp"

#include <cstdio>
#include <set>
#include <string>

int main() {
    int fails = 0;
    auto expect = [&](bool ok, const char * what) { if (!ok) { std::printf("FAIL %s\n", what); ++fails; } };
    auto history = [](const std::string & args) {
        std::string body = R"({"messages":[{"role":"user","content":"Look it up."},{"role":"assistant","content":"","tool_calls":[{"id":"call_0","function":{"name":"lookup","arguments":)";
        tqserve::jstr(body, args);
        body += R"(}}]},{"role":"tool","tool_call_id":"call_0","content":"ok"}]})";
        return tqserve::parse_request(body, 64, "", true);
    };
    {
        const auto req = history(R"({"id":1e400,"count":9007199254740993,"mode":"read","nested":[1e400,{"n":-0.01e+10,"s":"x"}]})");
        const std::string expected = "<function=lookup>\n<parameter=id>\n1e400\n</parameter>\n"
                                     "<parameter=count>\n9007199254740993\n</parameter>\n"
                                     "<parameter=mode>\nread\n</parameter>\n"
                                     "<parameter=nested>\n[1e400, {\"n\": -0.01e+10, \"s\": \"x\"}]\n</parameter>\n</function>";
        expect(req.ok && req.prompt_text.find(expected) != std::string::npos, "history renders exact numeric literals and other parameters");
    }
    {
        const auto req = history(R"({"mode":"read","id":e})");
        expect(req.ok && req.prompt_text.find("<function=lookup>\n</function>\n</tool_call>") != std::string::npos,
               "malformed historical arguments render an empty function block");
    }
    {   // clients pair calls and results by id over the whole chat: two answers with the same call must not share an id
        tqserve::DecodeResult r;
        r.tool_calls = {{"ls", "{}"}, {"ls", "{}"}};
        std::set<std::string> ids;
        const auto collect = [&](const tqllm::Json & message) {
            const auto * calls = message.get("tool_calls");
            if (calls) for (const auto & c : calls->arr) ids.insert(c.get("id")->str);
        };
        for (int answer = 0; answer < 2; ++answer) {
            collect(*tqllm::parse_json(tqserve::completion_json("m", {r}, true)).get("choices")->arr.at(0).get("message"));
            std::string chunk;
            tqserve::tool_calls_json(chunk, r.tool_calls, true);  // what StreamWriter::close() puts into its last delta
            collect(tqllm::parse_json("{" + chunk + "}"));
        }
        expect(ids.size() == 8, "every tool call has its own id: two answers, two calls each, whole and streamed");
    }
    {
        tqserve::DecodeResult r;
        r.text = "Checking both cities.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>\n"
                 "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        tqserve::extract_tool_calls(r);
        expect(r.tool_calls.size() == 2, "two parallel calls");
        expect(r.tool_calls.size() == 2 && r.tool_calls[0].name == "get_weather" && r.tool_calls[0].arguments == "{\"city\": \"Tokyo\"}",
               "first call: string parameter");
        expect(r.tool_calls.size() == 2 && r.tool_calls[1].arguments == "{\"city\": \"Paris\", \"days\": 3}", "second call: JSON number kept as JSON");
        expect(r.text == "Checking both cities." && r.finish_reason == "tool_calls", "text before the first call kept, finish tool_calls");
    }
    {
        tqserve::DecodeResult r;
        r.text = "<function=a>\n<parameter=x>\n[1, 2]\n</parameter>\n</function>\n<function=b>\n<parameter=y>\n{\"k\": true}\n</parameter>\n</function>\n"
                 "<function=c>\n</function>";
        tqserve::extract_tool_calls(r);
        expect(r.tool_calls.size() == 3, "three calls without <tool_call> markers (the detokenizer drops them)");
        expect(r.tool_calls.size() == 3 && r.tool_calls[0].arguments == "{\"x\": [1, 2]}" && r.tool_calls[1].arguments == "{\"y\": {\"k\": true}}" &&
                   r.tool_calls[2].name == "c" && r.tool_calls[2].arguments == "{}", "arrays, objects, no parameters");
    }
    {
        tqserve::DecodeResult r;
        r.text = "No tools needed: 42.";
        tqserve::extract_tool_calls(r);
        expect(r.tool_calls.empty() && r.text == "No tools needed: 42." && r.finish_reason == "length", "no calls: unchanged");
    }
    {
        // DeepSeek-V4.1 DSML format after the tokenizer drops the marker.
        tqserve::DecodeResult r;
        r.text = "Je vais explorer le repo pour me faire une idee.\n"
                 "< calls>\n"
                 "< invoke name=\"shell\">\n"
                 "< parameter name=\"command\" string=\"true\">ls -la /home/fred/projects/tqllm</ parameter>\n"
                 "< parameter name=\"tag\" string=\"true\">123</ parameter>\n"
                 "</ invoke>\n"
                 "< invoke name=\"glob\">\n"
                 "< parameter name=\"pattern\" string=\"true\">**/*</ parameter>\n"
                 "< parameter name=\"path\" string=\"true\">/home/fred/projects/tqllm</ parameter>\n"
                 "< parameter name=\"limit\" string=\"false\">200</ parameter>\n"
                 "</ invoke>\n"
                 "</ calls>";
        tqserve::extract_tool_calls(r);
        expect(r.tool_calls.size() == 2, "DSML: two parallel calls");
        expect(r.tool_calls.size() == 2 && r.tool_calls[0].name == "shell" &&
               r.tool_calls[0].arguments == "{\"command\": \"ls -la /home/fred/projects/tqllm\", \"tag\": \"123\"}",
               "DSML: string=true keeps numeric text as JSON string");
        expect(r.tool_calls.size() == 2 && r.tool_calls[1].name == "glob" &&
               r.tool_calls[1].arguments == "{\"pattern\": \"**/*\", \"path\": \"/home/fred/projects/tqllm\", \"limit\": 200}",
               "DSML: string=false keeps JSON number");
        expect(r.text == "Je vais explorer le repo pour me faire une idee." && r.finish_reason == "tool_calls",
               "DSML: prose before < calls> preserved and finish_reason=tool_calls");
    }
    {
        // DeepSeek-V4.1 DSML with the literal marker preserved.
        tqserve::DecodeResult r;
        r.text = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>\n"
                 "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke name=\"ping\">\n"
                 "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter name=\"ok\" string=\"false\">true</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>\n"
                 "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>\n"
                 "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>";
        tqserve::extract_tool_calls(r);
        expect(r.tool_calls.size() == 1 && r.tool_calls[0].name == "ping" &&
               r.tool_calls[0].arguments == "{\"ok\": true}" && r.text.empty() && r.finish_reason == "tool_calls",
               "DSML with literal marker parsed");
    }
    {
        tqserve::DecodeResult r;
        r.text = "Writing.\n< calls>\n< invoke name=\"write\">\n< parameter name=\"text\" string=\"true\">abc";
        tqserve::extract_tool_calls(r);
        expect(r.tool_calls.empty() && r.finish_reason == "length" &&
               r.text == "Writing.\n< calls>\n< invoke name=\"write\">\n< parameter name=\"text\" string=\"true\">abc",
               "DSML: call cut inside a parameter is dropped, finish_reason kept, raw text preserved");
    }
    {
        tqserve::DecodeResult r;
        r.text = "Writing.\n< calls>\n< invoke name=\"write\">\n< parameter name=\"text\" string=\"true\">abc";
        r.finish_reason = "stop";
        r.at_stop_text = true;
        tqserve::extract_tool_calls(r);
        expect(r.tool_calls.empty() && r.finish_reason == "stop" && r.text == "Writing.",
               "DSML: call cut by client stop text drops markup and keeps stop");
    }
    {
        tqserve::DecodeResult r;
        r.text = "< calls>\n< invoke name=\"write\">\n< parameter name=\"text\" string=\"true\">abc</ parameter>\n</ inv";
        tqserve::extract_tool_calls(r);
        expect(r.tool_calls.empty() && r.finish_reason == "length" &&
               r.text == "< calls>\n< invoke name=\"write\">\n< parameter name=\"text\" string=\"true\">abc</ parameter>\n</ inv",
               "DSML: call cut before </ invoke> is dropped and raw text preserved");
    }
    {
        tqserve::DecodeResult r;
        r.text = "< calls>\n< invoke name=\"ping\">\n</ invoke>\n< invoke name=\"write\">\n< parameter name=\"text\" string=\"true\">ab";
        tqserve::extract_tool_calls(r);
        expect(r.tool_calls.empty() && r.finish_reason == "length" &&
               r.text == "< calls>\n< invoke name=\"ping\">\n</ invoke>\n< invoke name=\"write\">\n< parameter name=\"text\" string=\"true\">ab",
               "DSML: a cut second invocation discards the whole envelope and preserves raw text");
    }
    for (const std::string tail : {"", " \t\n"}) {
        tqserve::DecodeResult r;
        r.text = "Checking.\n< calls>< invoke name=\"ping\"></ invoke>" + tail;
        tqserve::extract_tool_calls(r);
        expect(r.tool_calls.empty() && r.finish_reason == "length" &&
               r.text == "Checking.\n< calls>< invoke name=\"ping\"></ invoke>" + tail,
               "DSML: a closed invocation alone is not a closed envelope and preserves raw text");
    }
    for (const std::string tail : {"<", "< invoke"}) {
        tqserve::DecodeResult r;
        r.text = "Checking.\n< calls>" + tail;
        tqserve::extract_tool_calls(r);
        expect(r.tool_calls.empty() && r.finish_reason == "length" &&
               r.text == "Checking.\n< calls>" + tail,
               "DSML: an envelope cut before its first invocation preserves raw text");
    }
    for (const std::string tail : {std::string("< calls>\n< invoke name=\"write\">< parameter name=\"text\" string=\"true\">ab"),
                                   std::string("< calls>"), std::string("< cal"),
                                   std::string("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C cal")}) {
        tqserve::DecodeResult r;
        r.text = "Checking.\n< calls>< invoke name=\"ping\"></ invoke></ calls>\n" + tail;
        tqserve::extract_tool_calls(r);
        expect(r.tool_calls.size() == 1 && r.tool_calls[0].name == "ping" && r.finish_reason == "length" &&
               r.text == "Checking.\n" + tail,
               "DSML: cut second block or opener after </ calls> keeps length and preserves tail");
        tqserve::DecodeResult s;
        s.text = "Checking.\n< calls>< invoke name=\"ping\"></ invoke></ calls>\n" + tail;
        s.finish_reason = "stop";
        s.at_stop_text = true;
        tqserve::extract_tool_calls(s);
        expect(s.tool_calls.size() == 1 && s.tool_calls[0].name == "ping" && s.finish_reason == "stop" &&
               s.text == "Checking.",
               "DSML: stop-cut second block or opener after </ calls> keeps stop and strips tail");
    }
    {
        tqserve::DecodeResult r;
        r.text = "The marker < calls>";
        tqserve::extract_tool_calls(r);
        expect(r.tool_calls.empty() && r.finish_reason == "length" && r.text == "The marker < calls>",
               "DSML: a bare envelope opener at EOF stays prose");
    }
    {
        tqserve::DecodeResult r;
        r.text = "< calls>\n< invoke name=\"write\">\n< parameter name=\"text\" string=\"true\">see <tool_call><function=ping></function></tool_call> here</ parameter>\n"
                 "</ invoke>\n</ calls>";
        tqserve::extract_tool_calls(r);
        expect(r.tool_calls.size() == 1 && r.tool_calls[0].name == "write" &&
                   r.tool_calls[0].arguments == "{\"text\": \"see <tool_call><function=ping></function></tool_call> here\"}",
               "DSML: dialect chosen by the earliest opener, not by argument content");
    }
    {
        tqserve::DecodeResult r;
        r.text = "< calls>\n< invoke name=\"write\">\n< parameter name=\"text\" string=\"true\">a </ calls> b</ parameter>\n</ invoke>\n</ calls>";
        tqserve::extract_tool_calls(r);
        expect(r.tool_calls.size() == 1 && r.tool_calls[0].arguments == "{\"text\": \"a </ calls> b\"}",
               "DSML: </ calls> inside a value does not end the envelope early");
    }
    {
        tqserve::DecodeResult r;
        r.text = "< calls>\n< invoke name=\"write\">\n< parameter name=\"text\" string=\"true\">a </ invoke> b</ parameter>\n</ invoke>\n</ calls>";
        tqserve::extract_tool_calls(r);
        expect(r.tool_calls.size() == 1 && r.tool_calls[0].arguments == "{\"text\": \"a </ invoke> b\"}",
               "DSML: </ invoke> inside a value does not end the invocation early");
    }
    {
        tqserve::DecodeResult r;
        r.text = "< calls></ calls>< invoke name=\"ping\"></ invoke>";
        tqserve::extract_tool_calls(r);
        expect(r.tool_calls.empty() && r.finish_reason == "length", "DSML: invocation after an empty envelope is outside it");
    }
    {
        tqserve::DecodeResult r;
        r.text = "Use `< invoke name=\"ping\"></ invoke>` to ping.";
        tqserve::extract_tool_calls(r);
        expect(r.tool_calls.empty() && r.finish_reason == "length" && r.text == "Use `< invoke name=\"ping\"></ invoke>` to ping.",
               "DSML: bare invoke without envelope stays prose");
    }
    {
        tqserve::DecodeResult r;
        r.text = "The marker < calls> is literal.";
        tqserve::extract_tool_calls(r);
        expect(r.tool_calls.empty() && r.finish_reason == "length" && r.text == "The marker < calls> is literal.",
               "DSML: a marker mentioned in prose stays literal");
    }
    {
        tqserve::DecodeResult r;
        r.text = "The marker < calls> is literal.\n<function=ping></function>";
        tqserve::extract_tool_calls(r);
        expect(r.tool_calls.size() == 1 && r.tool_calls[0].name == "ping" && r.finish_reason == "tool_calls" &&
                   r.text == "The marker < calls> is literal.",
               "DSML: a prose mention before a legacy call does not select DSML");
    }
    struct ArgumentCase { std::string value, expected; };
    for (const ArgumentCase &c : {ArgumentCase{"9007199254740993", "9007199254740993"},
                                  ArgumentCase{"1e400", "1e400"},
                                  ArgumentCase{"01", "\"01\""},
                                  ArgumentCase{"1+2", "\"1+2\""},
                                  ArgumentCase{"{\"k\":[9007199254740993, 1e400, {\"n\":-0.01e+10}]}",
                                               "{\"k\":[9007199254740993, 1e400, {\"n\":-0.01e+10}]}"},
                                  ArgumentCase{" {\"k\": [1, 2]} ", " {\"k\": [1, 2]} "},
                                  ArgumentCase{"\"\xc0\"", R"("\"\ufffd\"")"},
                                  ArgumentCase{"\"9007199254740993\"", "\"9007199254740993\""}}) {
        tqserve::DecodeResult r;
        r.text = "< calls>< invoke name=\"get\">< parameter name=\"id\" string=\"false\">" + c.value +
                 "</ parameter></ invoke></ calls>";
        tqserve::extract_tool_calls(r);
        const std::string label = "DSML: strict JSON argument " + c.value;
        expect(r.tool_calls.size() == 1 && r.tool_calls[0].arguments == "{\"id\": " + c.expected + "}", label.c_str());
    }
    {
        tqserve::DecodeResult r;
        r.text = "<tool_call>\n<function=forest_growth_forecast>\n"
                 "<parameter=location>\nYellowstone\n</parameter>\n"
                 "<parameter=years>\n5\n</parameter>\n"
                 "<parameter=include_human_impact>\nTrue\n</parameter>\n"
                 "<parameter=dry_run>\nFalse\n</parameter>\n"
                 "<parameter=label>\nTrue\n</parameter>\n"
                 "</function>\n</tool_call>";
        std::map<std::string, std::set<std::string>> sp;
        sp["forest_growth_forecast"].insert("label");
        tqserve::extract_tool_calls(r, &sp);
        expect(r.tool_calls.size() == 1 &&
                   r.tool_calls[0].arguments ==
                       "{\"location\": \"Yellowstone\", \"years\": 5, \"include_human_impact\": true, "
                       "\"dry_run\": false, \"label\": \"True\"}",
               "XML tool call coerces Python True/False to JSON booleans unless parameter is typed string");
    }
    {
        const auto tools = tqllm::parse_json(R"([{
            "type": "function",
            "function": {
                "name": "cfg",
                "parameters": {
                    "type": "object",
                    "$defs": {
                        "OptStr": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "OptBool": {"anyOf": [{"type": "boolean"}, {"type": "null"}]}
                    },
                    "definitions": {
                        "LegacyStr": {"const": "True"}
                    },
                    "properties": {
                        "opt_str": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "ref_str": {"$ref": "#/$defs/OptStr"},
                        "ref_legacy": {"$ref": "#/definitions/LegacyStr"},
                        "enum_null": {"enum": ["True", null]},
                        "str_int": {"type": ["string", "integer"]},
                        "const_true_str": {"const": "True"},
                        "int_only": {"type": "integer"},
                        "flag": {"type": "boolean"},
                        "opt_bool": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
                        "ref_bool": {"$ref": "#/$defs/OptBool"},
                        "untyped": {}
                    }
                }
            }
        }])");
        const auto sp = tqserve::tool_string_params(tools);
        const auto nb = tqserve::tool_no_py_bool_params(tools);
        tqserve::DecodeResult r;
        r.text = "<tool_call>\n<function=cfg>\n"
                 "<parameter=opt_str>\nTrue\n</parameter>\n"
                 "<parameter=ref_str>\nFalse\n</parameter>\n"
                 "<parameter=ref_legacy>\nTrue\n</parameter>\n"
                 "<parameter=enum_null>\nTrue\n</parameter>\n"
                 "<parameter=str_int>\nTrue\n</parameter>\n"
                 "<parameter=const_true_str>\nFalse\n</parameter>\n"
                 "<parameter=int_only>\nTrue\n</parameter>\n"
                 "<parameter=flag>\nTrue\n</parameter>\n"
                 "<parameter=opt_bool>\nFalse\n</parameter>\n"
                 "<parameter=ref_bool>\nTrue\n</parameter>\n"
                 "<parameter=untyped>\nFalse\n</parameter>\n"
                 "</function>\n</tool_call>";
        tqserve::extract_tool_calls(r, &sp, &nb);
        const std::string expected =
            "{\"opt_str\": \"True\", \"ref_str\": \"False\", \"ref_legacy\": \"True\", "
            "\"enum_null\": \"True\", \"str_int\": \"True\", \"const_true_str\": \"False\", "
            "\"int_only\": \"True\", \"flag\": true, \"opt_bool\": false, "
            "\"ref_bool\": true, \"untyped\": false}";
        expect(r.tool_calls.size() == 1 && r.tool_calls[0].arguments == expected,
               "XML True/False coercion applies only when schema allows bool or lacks type info, never when string allowed");
    }
    std::printf("tool calls: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
