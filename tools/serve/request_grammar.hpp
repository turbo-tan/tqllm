#pragma once
// Structured output, with llama.cpp's request fields: "grammar" (GBNF), "json_schema", "response_format". A request the
// server cannot hold to its grammar is an error, never a reply without it. What the converter itself leaves out of a schema
// (the range of a "number", a "pattern" without ^ and $) is listed in docs/reference/options.md.
#include "json_out.hpp"
#include "tqllm/grammar.hpp"
#include "tqllm/tokenizer.hpp"

#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

namespace tqserve {
struct RequestGrammar {
    std::string gbnf;            // "": none
    bool or_tool_call = false;   // the request has tools: the reply matches the schema or is a tool call
    std::shared_ptr<const tqllm::TokenConstraint> constraint;  // the grammar on this server's tokenizer (attach_grammar)
};

// the error, or ""; body: the text root was parsed from, so that a schema keeps its numbers digit for digit
// (out.gbnf stays empty for a request without a grammar)
inline std::string read_request_grammar(const tqllm::Json & root, const std::string & body, bool ignore_eos, RequestGrammar & out) {
    using tqllm::Json;
    auto given = [&](const Json & o, const char * key) { const auto * x = o.get(key); return x && x->kind != Json::Null ? x : nullptr; };
    const auto * grammar = given(root, "grammar"), * schema = given(root, "json_schema"), * format = given(root, "response_format");
    if (grammar && grammar->kind != Json::String) return "\"grammar\" must be a string (GBNF)";
    if (grammar && grammar->str.empty()) grammar = nullptr;
    if (const auto * lazy = given(root, "grammar_lazy"); grammar && lazy && !((lazy->kind == Json::Bool || lazy->kind == Json::Number) && lazy->num == 0)) return "\"grammar_lazy\" is not supported";
    std::string text;  // the schema as JSON
    auto source = [&](const Json & v) { return body.substr(v.src_begin, v.src_end - v.src_begin); };
    if (schema) {
        if (schema->kind != Json::Object) return "\"json_schema\" must be an object";
        text = source(*schema);
    }
    if (format) {
        if (format->kind != Json::Object) return "\"response_format\" must be an object";
        const auto * type = format->get("type");
        if (!type || type->kind != Json::String) return "response_format needs a \"type\": \"text\", \"json_object\" or \"json_schema\"";
        const std::string & t = type->str;
        const Json * s = nullptr;
        if (t == "json_object") s = given(*format, "schema");
        else if (t == "json_schema") {
            const auto * wrap = given(*format, "json_schema");  // chat completions nest it; the Responses API does not
            s = wrap && wrap->kind == Json::Object ? given(*wrap, "schema") : given(*format, "schema");
            if (!s) return "response_format json_schema needs a \"schema\"";
        } else if (t != "text") {
            return "response_format type must be one of \"text\", \"json_object\" or \"json_schema\", but got: " + t;
        }
        if (s && s->kind != Json::Object) return "the response_format schema must be an object";
        if (s) text = source(*s);
        if (t == "json_object" && (s ? s->obj.empty() : text.empty())) text = R"({"type":"object"})";  // {} alone allows any value
    }
    if (grammar && !text.empty()) return "give a grammar or a JSON schema, not both";
    if (!grammar && text.empty()) return {};
    if (ignore_eos) return "\"ignore_eos\" cannot be used with a grammar";
    const auto * tools = given(root, "tools");
    const auto * choice = given(root, "tool_choice");
    const bool has_tools = tools && tools->kind == Json::Array && !tools->arr.empty() &&
                           !(choice && choice->kind == Json::String && choice->str == "none");
    if (grammar && has_tools) return "a custom grammar cannot be used with tools";
    out.or_tool_call = has_tools;
    if (grammar) { out.gbnf = grammar->str; return {}; }
    try { out.gbnf = tqllm::json_schema_to_gbnf(text); }
    catch (const std::exception & e) { return std::string("JSON schema: ") + e.what(); }
    return {};
}

// the request's grammar on this tokenizer, as req.grammar.constraint; the error, or ""
template <class ReqT>
inline std::string attach_grammar(ReqT & req, const tqllm::Tokenizer & tokenizer, bool engine_has_it, const std::string & think_close) {
    if (req.grammar.gbnf.empty()) return {};
    if (!engine_has_it) return "this model's engine has no grammar support (grammar, json_schema, response_format)";
    tqllm::GrammarOptions o;
    if (req.thinking) {
        const auto close = tokenizer.encode(think_close);
        if (close.size() != 1) return "a grammar needs thinking off with this model";
        o.start_after = close[0];
    }
    if (req.grammar.or_tool_call) {
        const auto open = tokenizer.special_id("<tool_call>");
        if (open == ~0u) return "a JSON schema cannot be used with tools on this model";
        o.or_free_from = open;
    }
    try { req.grammar.constraint = tqllm::make_grammar(tokenizer, req.grammar.gbnf, o); }
    catch (const std::exception & e) { return std::string("grammar: ") + e.what(); }
    return {};
}

// the constraint after these tokens of the reply; null for null
inline std::shared_ptr<const tqllm::TokenConstraint> constraint_after(const std::shared_ptr<const tqllm::TokenConstraint> & from,
                                                                     std::initializer_list<const std::vector<uint32_t> *> replies) {
    if (!from) return nullptr;
    std::shared_ptr<tqllm::TokenConstraint> c = from->clone();
    for (const auto * ids : replies)
        for (const uint32_t id : *ids)
            if (!c->accept(id)) throw std::runtime_error("the reply left its grammar");
    return c;
}
}  // namespace tqserve
