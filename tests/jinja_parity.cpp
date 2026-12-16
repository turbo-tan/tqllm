// test-jinja: renders the shared chat-template cases (tests/template/cases.json) through llama.cpp's Jinja engine (vendored) with
// the Qwen3.8 chat template and compares with tqserve's native renderer (tqserve::parse_request). Host-only, no CUDA.
// usage: test-jinja [template.jinja] [cases.json] [dump_dir]   (dump_dir: also writes each Jinja render, for tests/template/compare_jinja.py)
#include "tools/serve/jinja_template.hpp"
#include "tools/serve/session.hpp"

#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>

static std::string slurp(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "cannot open " << path << "\n"; std::exit(2); }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static size_t first_diff(const std::string & a, const std::string & b) {
    size_t i = 0;
    while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
    return i;
}

// The native renderer follows the community "froggeric v22" Qwen template for tool prompts and inline <think> in assistant turns;
// the model's own shipped template (what llama.cpp renders) does not. These cases are expected to differ and are reported only.
static bool known_template_difference(const std::string & name) {
    return name == "D_tools" || name == "E_tool_multiturn" || name == "E2_tool_dict_args_2calls" || name == "H_inline_think";
}

int main(int argc, char ** argv) {
    {
        tqserve::JinjaTemplate t(R"({% set msg = dict(messages[0], content_blocks=["new"]) -%}
{{ msg.role }}:{{ msg.content_blocks[0] }}:{{ messages[0].content_blocks[0] }})");
        const auto msgs = tqllm::parse_json(R"([{"role":"user","content_blocks":["old"]}])");
        const std::string got = t.render(msgs, nullptr, false, nullptr);
        if (got != "user:new:old") { std::fprintf(stderr, "dict copy and override: got %s\n", got.c_str()); return 1; }
    }
    {  // **kwargs / *args unpacking (calls, filters, tests, call blocks) + chained comparisons + error checks
        tqserve::JinjaTemplate t(R"({% set d = namespace(v={}) -%}
{%- for k, v in messages[0].items() if k != "skip" -%}{%- set d.v = dict(d.v, **{k: v}) -%}{%- endfor -%}
{%- set ok = 1 <= d.v.n <= 100 and not (1 <= d.v.hi <= 100) and not (1 <= d.v.lo <= 100) -%}
{%- set eq_chain = (1 <= 2 == True) -%}
{%- set sc = (0 > 1 > (1 / 0)) -%}
{%- set opts = {"sort_keys": true, "separators": [",", ":"]} -%}
{%- set in_ok = ("a" in "ab" in "abc") -%}
{%- macro wrap(p, q=0) -%}[{{ p }}:{{ q }}:{{ caller() }}]{%- endmacro -%}
{%- set cw = namespace(s="") -%}
{%- set kw = {"q": 7} -%}
{%- set pa = ["hi"] -%}
{%- call wrap(*pa, **kw) -%}ok{%- endcall -%}|{{ d.v | tojson(**opts) }}:{{ ok }}:{{ eq_chain }}:{{ sc }}:{{ in_ok }}:{{ 5 is in(*[[1, 5, 9]]) }})");
        const auto msgs = tqllm::parse_json(R"([{"n":50,"hi":101,"lo":0,"skip":"x"}])");
        const std::string got = t.render(msgs, nullptr, false, nullptr);
        if (got != R"([hi:7:ok]|{"hi":101,"lo":0,"n":50}:True:False:False:True:True)") {
            std::fprintf(stderr, "kwargs unpack + chained cmp: got %s\n", got.c_str());
            return 1;
        }
        // Single evaluation of middle operand in chained comparison:
        {
            tqserve::JinjaTemplate tm(R"({% set c = namespace(n=0) -%}
{%- macro bump() -%}{%- set c.n = c.n + 1 -%}5{%- endmacro -%}
{%- set r = 1 <= (bump() | int) <= 9 -%}{{ r }}:{{ c.n }})");
            const auto em = tqllm::parse_json("[]");
            const std::string g = tm.render(em, nullptr, false, nullptr);
            if (g != "True:1") { std::fprintf(stderr, "chained cmp single-eval: got %s\n", g.c_str()); return 1; }
        }
        // Error checks: duplicate kwargs, non-object **, non-string ** key, non-array *, positional/* after **
        const char * bad_tpls[] = {
            R"({{ dict(a=1, **{"a": 2}) }})",
            R"({{ dict(**{"a": 1}, **{"a": 2}) }})",
            R"({{ dict(**[1, 2]) }})",
            R"({{ dict(**{1: "a"}) }})",
            R"({{ range(*5) }})",
            R"({{ dict(**{"a": 1}, 2) }})",
            R"({{ dict(a=1, *[2]) }})",
        };
        const auto em = tqllm::parse_json("[]");
        for (const char * src : bad_tpls) {
            bool threw = false;
            try {
                tqserve::JinjaTemplate bt(src);
                (void) bt.render(em, nullptr, false, nullptr);
            } catch (const std::exception &) {
                threw = true;
            }
            if (!threw) { std::fprintf(stderr, "expected Jinja error for: %s\n", src); return 1; }
        }
    }
    {  // tojson(sort_keys=true) (Inkling-2's tool_declare): keys sorted at every level, compact separators
        tqserve::JinjaTemplate t(R"({{- tools | tojson(sort_keys=true, separators=(",", ":")) -}})");
        const auto tools = tqllm::parse_json(R"([{"z":1,"a":{"y":2,"b":3}}])");
        const auto msgs = tqllm::parse_json("[]");
        const std::string got = t.render(msgs, &tools, false, nullptr);
        if (got != R"([{"a":{"b":3,"y":2},"z":1}])") { std::fprintf(stderr, "tojson sort_keys: got %s\n", got.c_str()); return 1; }
    }
    {
        tqserve::JinjaTemplate t(R"({% set args = messages[0].tool_calls[0].function.arguments -%}
{{ args.id }}:{{ args.mode }}:{{ args.nested | tojson }}:{{ args.small + 3 }})");
        const auto msgs = tqllm::parse_json(R"([{"tool_calls":[{"function":{"arguments":"{\"id\":1e400,\"mode\":\"read\",\"nested\":[9007199254740993,{\"v\":-0.01e+10}],\"small\":2}"}}]}])");
        try {
            const std::string got = t.render(msgs, nullptr, false, nullptr);
            if (got != R"(1e400:read:[9007199254740993, {"v": -0.01e+10}]:5)") {
                std::fprintf(stderr, "Jinja historical tool arguments: got %s\n", got.c_str());
                return 1;
            }
        } catch (const std::exception & e) {
            std::fprintf(stderr, "Jinja historical tool arguments: %s\n", e.what());
            return 1;
        }
    }
    const std::string tpl_path = argc > 1 ? argv[1] : "tests/template/qwen38_chat_template.jinja";
    const std::string cases_path = argc > 2 ? argv[2] : "tests/template/cases.json";
    tqserve::JinjaTemplate tpl(slurp(tpl_path));
    const std::string cases_text = slurp(cases_path);
    tqllm::Json cases = tqllm::Parser(cases_text).parse();
    int bad = 0;
    for (const auto & [name, body_json] : cases.obj) {
        // re-serialise the case body for parse_request
        std::string body;
        {
            struct W {
                static void w(std::string & o, const tqllm::Json & j) {
                    switch (j.kind) {
                        case tqllm::Json::Null: o += "null"; break;
                        case tqllm::Json::Bool: o += j.num != 0 ? "true" : "false"; break;
                        case tqllm::Json::Number: { std::ostringstream n; n << j.num; o += n.str(); break; }
                        case tqllm::Json::String: tqserve::jstr(o, j.str); break;
                        case tqllm::Json::Array: o += '['; for (size_t i = 0; i < j.arr.size(); ++i) { if (i) o += ','; w(o, j.arr[i]); } o += ']'; break;
                        case tqllm::Json::Object: o += '{'; for (size_t i = 0; i < j.obj.size(); ++i) { if (i) o += ','; tqserve::jstr(o, j.obj[i].first); o += ':'; w(o, j.obj[i].second); } o += '}'; break;
                    }
                }
            };
            W::w(body, body_json);
        }
        const auto native = tqserve::parse_request(body, 512, "", true, true);
        if (!native.ok) { std::cout << name << ": native parse failed: " << native.error << "\n"; ++bad; continue; }
        const tqllm::Json * messages = body_json.get("messages");
        const tqllm::Json * tools = body_json.get("tools");
        tqllm::Json kwargs;
        kwargs.kind = tqllm::Json::Object;
        if (const auto * kw = body_json.get("chat_template_kwargs")) kwargs = *kw;
        if (const auto * e = body_json.get("reasoning_effort")) kwargs.obj.push_back({"reasoning_effort", *e});
        std::string rendered;
        try {
            rendered = tpl.render(*messages, tools, true, &kwargs);
        } catch (const std::exception & e) {
            std::cout << name << ": jinja render failed: " << e.what() << "\n";
            ++bad;
            continue;
        }
        if (argc > 3) { std::ofstream(std::string(argv[3]) + "/" + name + ".txt", std::ios::binary) << rendered; }
        if (rendered == native.prompt_text) {
            std::cout << name << ": identical (" << rendered.size() << " bytes)\n";
        } else {
            const size_t d = first_diff(rendered, native.prompt_text);
            const bool known = known_template_difference(name);
            std::cout << name << (known ? ": differs (known: native follows froggeric v22)" : ": DIFFERENT") << " at byte " << d << "\n  jinja : ..." << rendered.substr(d > 40 ? d - 40 : 0, 120)
                      << "\n  native: ..." << native.prompt_text.substr(d > 40 ? d - 40 : 0, 120) << "\n";
            if (!known) ++bad;
        }
    }
    {  // parse_request with a renderer returns the Jinja render (what tqserve --jinja does), with enable_thinking from the request
        tqserve::PromptRenderer renderer = [&](const tqllm::Json & messages, const tqllm::Json * tools, const tqllm::Json & kwargs) {
            return tpl.render(messages, tools, true, &kwargs);
        };
        const std::string body = R"({"messages":[{"role":"user","content":"What is 2+2?"}],"chat_template_kwargs":{"enable_thinking":false}})";
        const auto viaparse = tqserve::parse_request(body, 512, "", true, true, "xhigh", &renderer, nullptr);
        tqllm::Json kw;
        kw.kind = tqllm::Json::Object;
        tqllm::Json f;
        f.kind = tqllm::Json::Bool;
        f.num = 0;
        kw.obj.push_back({"enable_thinking", f});
        const auto parsed_root = tqllm::parse_json(body);
        const std::string expect = tpl.render(*parsed_root.get("messages"), nullptr, true, &kw);
        const bool ok = viaparse.ok && viaparse.prompt_text == expect && !viaparse.thinking;
        std::cout << "parse_request with a Jinja renderer: " << (ok ? "identical" : "DIFFERENT") << "\n";
        bad += !ok;
        const auto sysparse = tqserve::parse_request(R"({"messages":[{"role":"user","content":"Hi"}]})", 512, "Be brief.", true, true, "xhigh", &renderer, nullptr);
        const bool sys_ok = sysparse.ok && sysparse.prompt_text.find("Be brief.") != std::string::npos;
        std::cout << "server --system reaches the Jinja template: " << (sys_ok ? "yes" : "NO") << "\n";
        bad += !sys_ok;
    }
    std::cout << (bad ? "FAIL" : "PASS") << ": " << cases.obj.size() << " cases, " << bad << " differ\n";
    return bad ? 1 : 0;
}
