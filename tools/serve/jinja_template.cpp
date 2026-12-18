#include "jinja_template.hpp"
#include "json_out.hpp"

#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "jinja/value.h"

#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace tqserve {

struct JinjaTemplate::Impl {
    std::string source;
    jinja::program prog;
};

JinjaTemplate::JinjaTemplate(const std::string & source) : impl_(std::make_shared<Impl>()) {
    impl_->source = source;
    jinja::lexer lexer;
    const auto lexed = lexer.tokenize(source);
    impl_->prog = jinja::parse_from_tokens(lexed);
}

static jinja::value to_value(const tqllm::Json & j, bool mark_input) {
    using K = tqllm::Json::Kind;
    switch (j.kind) {
        case K::Null: return jinja::mk_val<jinja::value_none>();
        case K::Bool: return jinja::mk_val<jinja::value_bool>(j.num != 0);
        case K::Number: {
            // Templates can still use the value as a number; direct rendering and tojson use the original literal.
            const double n = j.str.empty() ? j.num : std::strtod(j.str.c_str(), nullptr);
            if (std::floor(n) == n && std::fabs(n) < 9.0e15)
                return jinja::mk_val<jinja::value_int>(static_cast<int64_t>(n), j.str);
            return jinja::mk_val<jinja::value_float>(n, j.str);
        }
        case K::String: {
            auto s = jinja::mk_val<jinja::value_string>(j.str);
            if (mark_input) s->mark_input();
            return s;
        }
        case K::Array: {
            auto a = jinja::mk_val<jinja::value_array>();
            for (const auto & item : j.arr) a->push_back(to_value(item, mark_input));
            return a;
        }
        case K::Object: {
            auto o = jinja::mk_val<jinja::value_object>();
            for (const auto & [k, v] : j.obj) {
                auto ks = jinja::mk_val<jinja::value_string>(k);
                if (mark_input) ks->mark_input();
                o->insert(ks, to_value(v, mark_input));
            }
            return o;
        }
        case K::Raw: break;
    }
    throw std::runtime_error("unsupported JSON value");
}

// OpenAI clients send tool_calls[].function.arguments as a JSON string; templates iterate it as a mapping (arguments|items).
// llama.cpp parses it before rendering, so do the same (a string that is not valid JSON is kept as is).
static tqllm::Json normalise_messages(const tqllm::Json & messages) {
    tqllm::Json out = messages;
    if (out.kind != tqllm::Json::Array) return out;
    for (auto & m : out.arr) {
        if (m.kind != tqllm::Json::Object) continue;
        for (auto & [k, v] : m.obj) {
            if (k != "tool_calls" || v.kind != tqllm::Json::Array) continue;
            for (auto & tc : v.arr) {
                if (tc.kind != tqllm::Json::Object) continue;
                for (auto & [fk, fv] : tc.obj) {
                    if (fk != "function" || fv.kind != tqllm::Json::Object) continue;
                    for (auto & [ak, av] : fv.obj) {
                        if (ak != "arguments" || av.kind != tqllm::Json::String) continue;
                        try {
                            tqllm::Json parsed = parse_prompt_arguments(av.str);
                            if (parsed.kind == tqllm::Json::Object) av = std::move(parsed);
                        } catch (const std::exception &) {
                        }
                    }
                }
            }
        }
    }
    return out;
}

static bool is_canonical_role(const std::string & r) {
    return r == "system" || r == "developer" || r == "user" || r == "assistant" || r == "tool";
}

static jinja::value to_value_messages(const tqllm::Json & messages, bool mark_input) {
    if (!mark_input || messages.kind != tqllm::Json::Array) return to_value(messages, mark_input);
    auto a = jinja::mk_val<jinja::value_array>();
    for (const auto & item : messages.arr) {
        if (item.kind != tqllm::Json::Object) {
            a->push_back(to_value(item, true));
            continue;
        }
        const auto * role = item.get("role");
        // Preserve assistant-role special tokens (e.g. grounding tags like <|ref|>) while marking
        // untrusted non-assistant messages (system, developer, user, tool) as literal input.
        const bool is_assistant = role && role->kind == tqllm::Json::String && role->str == "assistant";
        if (is_assistant) {
            a->push_back(to_value(item, false));
            continue;
        }
        // Keep canonical role names unmarked so templates building dynamic role tokens
        // (e.g. `{{ '<|' ~ m.role ~ '|>' }}`) still emit genuine role control tokens.
        auto o = jinja::mk_val<jinja::value_object>();
        for (const auto & [k, v] : item.obj) {
            const bool field_mark = !(k == "role" && v.kind == tqllm::Json::String && is_canonical_role(v.str));
            auto ks = jinja::mk_val<jinja::value_string>(k);
            if (field_mark) ks->mark_input();
            o->insert(ks, to_value(v, field_mark));
        }
        a->push_back(std::move(o));
    }
    return a;
}

RenderedPrompt JinjaTemplate::render_parts(const tqllm::Json & messages, const tqllm::Json * tools, bool add_generation_prompt,
                                           const tqllm::Json * kwargs, const std::string & bos_token, const std::string & eos_token,
                                           bool mark_input) const {
    jinja::context ctx(impl_->source);
    ctx.set_val("messages", to_value_messages(normalise_messages(messages), mark_input));
    ctx.set_val("bos_token", jinja::mk_val<jinja::value_string>(bos_token));
    ctx.set_val("eos_token", jinja::mk_val<jinja::value_string>(eos_token));
    if (tools && tools->kind == tqllm::Json::Array && !tools->arr.empty()) ctx.set_val("tools", to_value(*tools, mark_input));
    if (add_generation_prompt) ctx.set_val("add_generation_prompt", jinja::mk_val<jinja::value_bool>(true));
    if (kwargs && kwargs->kind == tqllm::Json::Object) {
        for (const auto & [k, v] : kwargs->obj) ctx.set_val(k, to_value(v, false));
        // llama.cpp aliases: templates name the same switches differently
        if (const auto * e = kwargs->get("reasoning_effort"); e && e->kind == tqllm::Json::String) ctx.set_val("reasoning_strength", to_value(*e, false));
        if (const auto * p = kwargs->get("preserve_thinking"); p && p->kind == tqllm::Json::Bool) {
            const bool on = p->num != 0;
            ctx.set_val("clear_thinking", jinja::mk_val<jinja::value_bool>(!on));
            ctx.set_val("truncate_history_thinking", jinja::mk_val<jinja::value_bool>(!on));
            ctx.set_val("drop_thinking", jinja::mk_val<jinja::value_bool>(!on));
        }
    }
    jinja::runtime runtime(ctx);
    const jinja::value results = runtime.execute(impl_->prog);
    auto parts = jinja::runtime::gather_string_parts(results);
    RenderedPrompt out;
    size_t total = 0;
    for (const auto & part : parts->val_str.parts) total += part.val.size();
    out.text.reserve(total);
    for (const auto & part : parts->val_str.parts) {
        if (part.val.empty()) continue;
        const size_t beg = out.text.size();
        out.text += part.val;
        if (part.is_input) {
            if (!out.literal_ranges.empty() && out.literal_ranges.back().second == beg)
                out.literal_ranges.back().second = out.text.size();
            else
                out.literal_ranges.emplace_back(beg, out.text.size());
        }
    }
    return out;
}

std::string JinjaTemplate::render(const tqllm::Json & messages, const tqllm::Json * tools, bool add_generation_prompt,
                                  const tqllm::Json * kwargs, const std::string & bos_token, const std::string & eos_token,
                                  bool mark_input) const {
    return render_parts(messages, tools, add_generation_prompt, kwargs, bos_token, eos_token, mark_input).text;
}

std::function<std::string(const tqllm::Json &, const tqllm::Json *, const tqllm::Json &)>
chat_renderer(std::shared_ptr<const JinjaTemplate> tpl, std::string bos_token, std::string eos_token) {
    return [tpl = std::move(tpl), bos = std::move(bos_token), eos = std::move(eos_token)](
               const tqllm::Json & messages, const tqllm::Json * tools, const tqllm::Json & kwargs) {
        return tpl->render(messages, tools, true, &kwargs, bos, eos);
    };
}

std::function<RenderedPrompt(const tqllm::Json &, const tqllm::Json *, const tqllm::Json &)>
chat_parts_renderer(std::shared_ptr<const JinjaTemplate> tpl, std::string bos_token, std::string eos_token) {
    return [tpl = std::move(tpl), bos = std::move(bos_token), eos = std::move(eos_token)](
               const tqllm::Json & messages, const tqllm::Json * tools, const tqllm::Json & kwargs) {
        return tpl->render_parts(messages, tools, true, &kwargs, bos, eos, /*mark_input=*/true);
    };
}

}  // namespace tqserve

[[maybe_unused]] static const int tq_ci_probe_cpp = 1;  // CI timing probe, reverted
