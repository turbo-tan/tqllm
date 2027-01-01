// Structured output: the request fields, the grammar on a tokenizer, and the constrained draws of a verify block (no CUDA).
#include "request_grammar.hpp"
#include "constrained_pick.hpp"
#include "tiny_tokenizer.hpp"
#include "third_party/llama_grammar/nlohmann_json.hpp"

#include <chrono>
#include <cstdio>
#include <random>

namespace {
int failed = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); ++failed; } } while (0)

using tqllm::TokenConstraint;
using tqserve::RequestGrammar;

std::string field_error(const std::string & body, RequestGrammar & g, bool ignore_eos = false) {
    g = {};
    return tqserve::read_request_grammar(tqllm::parse_json(body), body, ignore_eos, g);
}

struct Req { RequestGrammar grammar; bool thinking = false; };

bool takes(const TokenConstraint & c, int id) { uint8_t k = 9; c.allowed(&id, 1, &k); return k == 1; }

// a reply drawn from random logits, `greedy` or from the allowed set; the whole vocabulary is the reference for allowed_top
std::vector<uint32_t> random_reply(const TokenConstraint & from, int vocab, uint32_t eos, std::mt19937 & rng, int cap) {
    auto c = from.clone();
    std::vector<uint32_t> out;
    std::normal_distribution<float> nd(0.f, 4.f);
    while (int(out.size()) < cap) {
        std::vector<float> lg(static_cast<size_t>(vocab));
        for (auto & v : lg) v = nd(rng);
        lg[eos] += 3.f;
        std::vector<int> ids(static_cast<size_t>(vocab)); for (int i = 0; i < vocab; ++i) ids[size_t(i)] = i;
        std::vector<uint8_t> keep(size_t(vocab), 0); c->allowed(ids.data(), ids.size(), keep.data());
        std::vector<std::pair<float, int>> all;
        for (int i = 0; i < vocab; ++i) if (keep[size_t(i)]) all.push_back({lg[size_t(i)], i});
        std::sort(all.begin(), all.end(), [](auto a, auto b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        CHECK(!all.empty()); if (all.empty()) break;
        const auto one = tqllm::allowed_top(*c, lg, 0.f);
        CHECK(one.size() == 1 && one[0] == all[0]);
        const auto near = tqllm::allowed_top(*c, lg, 5.f);
        while (all.back().first < all[0].first - 5.f) all.pop_back();
        CHECK(near == all);
        // what allowed() refuses, accept() refuses
        const int probe = int(rng() % uint32_t(vocab));
        CHECK(c->clone()->accept(uint32_t(probe)) == bool(keep[size_t(probe)]));
        const uint32_t t = uint32_t(near[rng() % near.size()].second);
        CHECK(c->accept(t));
        if (t == eos) return out;
        out.push_back(t);
    }
    return out;
}
}  // namespace

int main() {
    // ---- request fields -------------------------------------------------------------------------------------------
    RequestGrammar g;
    CHECK(field_error(R"({"messages":[]})", g).empty() && g.gbnf.empty());
    CHECK(field_error(R"({"grammar":null,"json_schema":null,"response_format":null})", g).empty() && g.gbnf.empty());
    CHECK(field_error(R"({"grammar":"","response_format":{"type":"text"}})", g).empty() && g.gbnf.empty());
    CHECK(field_error(R"({"grammar":"root ::= \"a\""})", g).empty() && g.gbnf == "root ::= \"a\"");
    const std::string schema = R"({"type":"object","properties":{"label":{"enum":["stop","noise"]}},"required":["label"],"additionalProperties":false})";
    std::vector<std::string> same;
    for (const auto & b : {R"({"json_schema":)" + schema + "}", R"({"response_format":{"type":"json_object","schema":)" + schema + "}}",
                           R"({"response_format":{"type":"json_schema","json_schema":{"name":"x","strict":true,"schema":)" + schema + "}}}",
                           R"({"response_format":{"type":"json_schema","schema":)" + schema + "}}"}) {
        CHECK(field_error(b, g).empty() && !g.gbnf.empty() && !g.or_tool_call);
        same.push_back(g.gbnf);
    }
    for (const auto & s : same) CHECK(s == same[0]);
    CHECK(field_error(R"({"response_format":{"type":"json_object"}})", g).empty() && !g.gbnf.empty());
    for (const char * bad : {R"({"grammar":7})", R"({"json_schema":"x"})", R"({"response_format":"json"})", R"({"response_format":{"type":"xml"}})",
                             R"({"response_format":{"type":"json_schema"}})", R"({"grammar":"root ::= \"a\"","json_schema":{"type":"object"}})",
                             R"({"json_schema":{"type":"nonsense"}})", R"({"json_schema":{"$ref":"#/nowhere"}})",
                             R"({"grammar":"root ::= \"a\"","grammar_lazy":true})", R"({"grammar":"root ::= \"a\"","tools":[{}]})"})
        if (field_error(bad, g).empty()) { std::printf("FAIL accepted: %s\n", bad); ++failed; }
    CHECK(!field_error(R"({"json_schema":{"type":"object"}})", g, true).empty());  // ignore_eos
    CHECK(field_error(R"({"json_schema":{"type":"object"},"tools":[{}]})", g).empty() && g.or_tool_call);
    CHECK(field_error(R"({"grammar":"root ::= \"a\"","tools":[{}],"tool_choice":"none"})", g).empty() && !g.or_tool_call);

    // ---- a tokenizer: every byte, words, and the special tokens ------------------------------------------------------
    TinyTokenizer tt;
    const auto & tok = tt.tok;
    const int V = tt.tokens;  // vocab_size() is the padded id space
    const uint32_t eos = tok.special_id("<|im_end|>"), close = tok.special_id("</think>"), call = tok.special_id("<tool_call>");
    CHECK(tok.is_eog(eos) && close != ~0u && call != ~0u);
    auto make = [&](const std::string & body, bool thinking, const char * think_close = "</think>") {
        Req r; r.thinking = thinking;
        const auto e = field_error(body, r.grammar);
        if (!e.empty()) std::printf("FAIL %s\n", e.c_str()), ++failed;
        const auto a = tqserve::attach_grammar(r, tok, true, think_close);
        if (!a.empty()) std::printf("FAIL %s\n", a.c_str()), ++failed;
        return r;
    };
    { Req none; CHECK(tqserve::attach_grammar(none, tok, false, "</think>").empty() && !none.grammar.constraint); }
    { Req r; r.grammar.gbnf = "root ::= \"a\""; CHECK(!tqserve::attach_grammar(r, tok, false, "</think>").empty() && !r.grammar.constraint); }  // engine without it
    for (const char * bad : {"root ::= (", "a ::= \"x\"", "root ::= missing", "root ::= root \"a\" | \"b\""}) {
        Req r; r.grammar.gbnf = bad;
        const auto e = tqserve::attach_grammar(r, tok, true, "</think>");
        if (e.size() < 12 || r.grammar.constraint) { std::printf("FAIL grammar accepted: %s\n", bad); ++failed; }
    }

    // ---- replies always match ---------------------------------------------------------------------------------------
    std::mt19937 rng(7);
    const auto label = make(R"({"json_schema":)" + schema + "}", false);
    for (int i = 0; i < 60; ++i) {
        const auto ids = random_reply(*label.grammar.constraint, V, eos, rng, 400);
        const auto j = nlohmann::json::parse(tok.decode(ids), nullptr, false);
        CHECK(j.is_object() && j.size() == 1 && (j["label"] == "stop" || j["label"] == "noise"));
    }
    const auto person = make(R"({"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object","properties":{"name":{"type":"string","minLength":1,"maxLength":6},"age":{"type":"integer","minimum":0,"maximum":120},"tags":{"type":"array","items":{"type":"boolean"},"minItems":1,"maxItems":3}},"required":["name","age","tags"],"additionalProperties":false}}}})", false);
    int whole = 0;
    for (int i = 0; i < 60; ++i) {
        const auto ids = random_reply(*person.grammar.constraint, V, eos, rng, 600);
        if (ids.size() == 600) continue;
        ++whole;
        // random bytes: the grammar checks characters, not that a UTF-8 sequence is the shortest or in range (llama.cpp's rule)
        std::string text = tok.decode(ids);
        for (auto & ch : text) if (ch & 0x80) ch = 'x';
        const auto j = nlohmann::json::parse(text, nullptr, false);
        if (j.is_discarded()) std::printf("not JSON: %s\n", text.c_str());
        CHECK(j.is_object() && j["name"].is_string() && j["age"].is_number_integer() && j["age"] >= 0 && j["age"] <= 120 && j["tags"].size() >= 1 && j["tags"].size() <= 3);
    }
    CHECK(whole >= 50);
    {   // a character over two tokens: the second half must complete it
        const auto r = make("{\"grammar\":\"root ::= [\xC3\xA9] \\\"!\\\"\"}", false);
        const auto ids = tok.encode("\xC3\xA9!");
        CHECK(ids.size() == 3);
        auto c = r.grammar.constraint->clone();
        CHECK(!takes(*c, int(ids[1])) && c->accept(ids[0]) && !takes(*c, int(ids[2])) && c->accept(ids[1]) && c->accept(ids[2]) && takes(*c, int(eos)) && !takes(*c, int(ids[2])));
        CHECK(c->accept(eos) && takes(*c, int(eos)) && !takes(*c, int(ids[0])));
    }

    // ---- thinking, tools, thinking budget ---------------------------------------------------------------------------
    const uint32_t nl = tok.encode("\n")[0], brace = tok.encode("{")[0], a = tok.encode("a")[0];
    {
        const auto r = make(R"({"json_schema":)" + schema + "}", true);
        auto c = r.grammar.constraint->clone();
        CHECK(takes(*c, int(a)) && takes(*c, int(call)) && !takes(*c, int(eos)) && c->accept(a) && c->accept(close));
        CHECK(takes(*c, int(nl)) && takes(*c, int(brace)) && !takes(*c, int(a)) && !takes(*c, int(call)));
        CHECK(c->accept(nl) && !takes(*c, int(nl)) && c->accept(brace) && !takes(*c, int(close)));
        // phase 2 of a thinking budget: cut inside the thinking, then the forced tag; and cut inside the answer
        const std::vector<uint32_t> cut{a, a}, forced{close}, answer{a, close, nl, brace}, none;
        CHECK(takes(*tqserve::constraint_after(r.grammar.constraint, {&cut, &forced}), int(brace)));
        const auto later = tqserve::constraint_after(r.grammar.constraint, {&answer, &none});
        CHECK(!takes(*later, int(brace)) && takes(*later, int(tok.encode("\"")[0])));
        CHECK(!tqserve::constraint_after(nullptr, {&cut}));
        CHECK(takes(*r.grammar.constraint, int(a)));  // the request's own is untouched
        Req two; two.thinking = true; two.grammar = r.grammar;
        CHECK(!tqserve::attach_grammar(two, tok, true, "two tokens").empty());
    }
    {
        const auto r = make(R"({"tools":[{}],"json_schema":)" + schema + "}", false);
        auto c = r.grammar.constraint->clone();
        CHECK(takes(*c, int(call)) && takes(*c, int(brace)) && !takes(*c, int(a)));
        auto d = c->clone();
        CHECK(d->accept(call) && takes(*d, int(a)) && takes(*d, int(eos)));
        CHECK(c->accept(brace) && !takes(*c, int(call)));
    }

    // ---- verify blocks: a chain and a tree, forbidden drafts included -------------------------------------------------
    {
        const auto r = make(R"({"grammar":"root ::= \"ab\" [cd] \"e\""})", false);
        auto id = [&](const char * s) { return int(tok.encode(s)[0]); };
        auto c = r.grammar.constraint->clone(); CHECK(c->accept(uint32_t(id("a"))));
        const int chain[4] = {id("a"), id("b"), id("e"), id("c")};
        tqllm::ConstraintRows rows(*c, chain, nullptr, 4);
        CHECK(rows.row(0) && takes(*rows.row(0), id("b")) && rows.row(1) && takes(*rows.row(1), id("c")) && !rows.row(2) && !rows.row(3));
        const int tree[6] = {id("a"), id("x"), id("b"), id("c"), id("d"), id("e")}, parents[6] = {-1, 0, 0, 2, 2, 4};
        tqllm::ConstraintRows t(*c, tree, parents, 6);
        CHECK(!t.row(1) && t.row(5) && takes(*t.row(5), int(eos)) && t.row(3) && takes(*t.row(3), id("e")) && !takes(*t.row(3), int(eos)));
    }
    // ---- hostile and ambiguous grammars end in an error, in bounded time -------------------------------------------------
    {
        const auto t0 = std::chrono::steady_clock::now();
        std::string chain = "root ::= r1 | r1\n", split = "root ::= r1 \"x\" | r1 \"y\"\n";
        for (int i = 1; i < 60; ++i) {
            const auto r = "r" + std::to_string(i), n = "r" + std::to_string(i + 1);
            chain += r + " ::= " + n + " | " + n + "\n"; split += r + " ::= " + n + " \"x\" | " + n + " \"y\"\n";
        }
        Req ok; ok.grammar.gbnf = chain + "r60 ::= \"a\"";
        CHECK(tqserve::attach_grammar(ok, tok, true, "</think>").empty());  // was 2^60 steps, one language
        Req bad; bad.grammar.gbnf = split + "r60 ::= \"a\"";
        CHECK(tqserve::attach_grammar(bad, tok, true, "</think>").find("ambiguous") != std::string::npos);
        const auto r = make(R"({"grammar":"root ::= \"a\" root \"b\" | \"a\" root \"c\" | \"a\""})", false);
        auto c = r.grammar.constraint->clone();
        bool stopped = false;
        try { for (int i = 0; i < 200; ++i) c->accept(a); } catch (const tqllm::ConstraintError &) { stopped = true; }
        CHECK(stopped);
        CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(60));
    }
    {   // a large ordinary schema stays inside the limit
        std::string many = R"({"json_schema":{"enum":[)";
        for (int i = 0; i < 5000; ++i) many += (i ? ",\"" : "\"") + std::string(1, char('a' + rng() % 26)) + std::to_string(rng()) + "\"";
        const auto r = make(many + "]}}", false);
        CHECK(random_reply(*r.grammar.constraint, V, eos, rng, 60).size() < 60);
    }
    {   // token rules take special tokens, text rules never do
        const auto r = make(R"({"grammar":"root ::= \"a\" <tool_call> \"a\""})", false);
        auto c = r.grammar.constraint->clone();
        CHECK(!takes(*c, int(call)) && c->accept(a) && takes(*c, int(call)) && !takes(*c, int(close)) && !takes(*c, int(a)));
        CHECK(c->accept(call) && !takes(*c, int(call)) && c->accept(a) && takes(*c, int(eos)));
        const auto dead = make(R"({"grammar":"root ::= \"a\" <[999999]>"})", false);
        auto d = dead.grammar.constraint->clone();
        CHECK(d->accept(a) && tqllm::allowed_top(*d, std::vector<float>(size_t(V), 1.f), 0.f).empty());
    }
    {   // numbers of a schema arrive digit for digit
        for (const char * n : {"12345678901234567", "100000000000000001", "-9007199254740993"}) {
            CHECK(field_error(std::string(R"({"json_schema":{"const":)") + n + "}}", g).empty() && g.gbnf.find(n) != std::string::npos);
        }
        for (const char * low : {"-9223372036854775808", "0"})
            CHECK(field_error(std::string(R"({"json_schema":{"type":"integer","minimum":)") + low + R"(,"maximum":9223372036854775807}})", g).empty());
        for (const char * top : {"9223372036854775807", "18446744073709551615", "1e30"}) {
            const auto r = make(std::string(R"({"json_schema":{"type":"integer","minimum":0,"maximum":)") + top + "}}", false);
            CHECK(!takes(*r.grammar.constraint, int(tok.encode("-")[0])) && takes(*r.grammar.constraint, int(tok.encode("7")[0])));
        }
    }
    std::printf(failed ? "%d checks failed\n" : "grammar: all checks passed\n", failed);
    return failed != 0;
}
