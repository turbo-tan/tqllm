#pragma once
// Server-wide effort flags (ServeOptions) and startup/monitor reasoning_effort resolution.
#include "jinja_template.hpp"
#include "mistral_tools.hpp"
#include "mongrelkv.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tqserve {

// tools_effort_low (requests with tools think at effort low) applies only when the operator named neither --reasoning nor
// --reasoning-effort: a CLI effort is the operator's choice for every request (#235 review, @fdematos)
inline bool tools_effort_low_by_default(bool reasoning_set, bool effort_set) { return !reasoning_set && !effort_set; }

struct StartupEffort {
    std::string default_effort;
    std::string mon_effort;
    std::vector<std::string> efforts;
};

struct ServeOptions {
    // thinking is on only by the template's default (no --reasoning): requests with tools think at effort low unless they
    // name enable_thinking or a reasoning_effort; agent loops spent their turn budget thinking (12-15)
    bool tools_effort_low = false;
    int draft_max = 0;            // --draft-max N: drafts per step (1..15); 0: the drafter's default (DFlash2 7, DSpark 3)
    uint32_t repeat_limit = 256;  // --repeat-limit N: one token N times in a row ends the request (0 = off)
    // the model's thinking tags (single special tokens): Qwen <think> / </think>, MiniMax-M3 <mm:think> / </mm:think>;
    // think_off: what a Jinja-rendered prompt still needs when thinking is off (the MiniMax template has no
    // enable_thinking: its answer starts right after the end tag; the Qwen template closes the block itself)
    std::string think_open = "<think>", think_close = "</think>", think_off;
    bool think_off_without_tools = false;  // think_off only for requests without tools (Inkling-2: a call may open the turn)
    // think_off opens the answer message, so think_close (one token) ends the reply (Inkling-2: after the answer's
    // <|end_message|> the model can open a thinking message and a second answer; the detokenizer joined all three)
    bool think_off_ends_at_close = false;
    bool model_opens_thinking = false;  // the template leaves the turn to the model: a reply thinks only when the prompt or the reply opens it
    std::string think_label;  // what the model writes after think_open before its thoughts (Gemma 4: "thought")
    bool keep_high = false;  // Inkling-2: template-native effort levels + Inkling-2 bare-name tool-call extraction
    bool verbatim_effort = false;  // template has its own reasoning_effort levels (e.g. DeepSeek-V4.1 low/medium/high/max/1..100, no xhigh): pass verbatim without changing tool-call parsing
    bool effort_has_high = false;  // template explicitly supports "high" (e.g. Qwen4): keep "high" instead of mapping high -> xhigh
    bool mistral_tools = false;   // Mistral Tekken v15: [TOOL_CALLS]<name>[ARGS]<json> special-token tool calls
    bool mistral_effort = false;  // Mistral NemoChonk: low/high/max effort mapping + validation
    bool effort_no_off = false;   // Jinja template handles off via enable_thinking=false and rejects reasoning_effort="off"
    bool muse_channels = false;   // Muse-Glimmer-1.5: <|start|>role to=channel<|message|>...<|eom|>/<|eot|>
    // Fail-closed MongrelKV configuration (disabled by default: zero overhead on standard requests).
    tqllm::MongrelKvConfig mongrel_kv;
    // Non-owning pointer to the server-owned MongrelKvHostCache instance (null when unused).
    tqllm::MongrelKvHostCache * mongrel_kv_cache = nullptr;
};
inline ServeOptions & serve_options() {  // set by tqserve's main before the first request
    static ServeOptions o;
    return o;
}

// Gemma 4: <|channel>thought\n ... <channel|>answer. The model opens the block itself, and only when it thinks.
template <class TokenizerT> inline void detect_gemma_thinking(const TokenizerT & tokenizer, ServeOptions & so) {
    if (tokenizer.special_id("<|channel>") == ~0u || tokenizer.special_id("<channel|>") == ~0u) return;
    so.think_open = "<|channel>"; so.think_close = "<channel|>"; so.think_label = "thought";
    so.model_opens_thinking = true;
}
// The thoughts without the label; a start that can still become the label is held back (streaming).
inline std::string_view drop_think_label(std::string_view reasoning, const std::string & label) {
    if (label.empty() || !reasoning.starts_with(label)) return label.starts_with(reasoning) ? std::string_view() : reasoning;
    const auto rest = reasoning.substr(label.size());
    const size_t at = rest.find_first_not_of(" \t\r\n");
    return at == 0 ? reasoning : at == std::string_view::npos ? std::string_view() : rest.substr(at);
}
// What a template does without enable_thinking, as Hugging Face, vLLM and llama.cpp render it: one that gives it the
// default false (Gemma 4) does not think; the others that name it, or <think>, do.
inline std::string without_blanks(std::string_view src) {
    std::string s;
    for (char c : src) if (c != ' ' && c != '\n' && c != '\t' && c != '\r') s += c;
    return s;
}
inline bool template_can_think(std::string_view src, bool has_effort) {
    return has_effort || src.find("enable_thinking") != std::string_view::npos || src.find("<think>") != std::string_view::npos;
}
inline bool template_thinks_by_default(std::string_view src, bool has_effort) {
    return without_blanks(src).find("enable_thinking|default(false") == std::string::npos && template_can_think(src, has_effort);
}
// Started without --reasoning: a named --reasoning-effort other than off / none asks a template that can think to do so.
inline bool thinks_at_start(std::string_view src, bool has_effort, bool effort_set, const std::string & effort) {
    return template_thinks_by_default(src, has_effort) ||
           (effort_set && effort != "off" && effort != "none" && template_can_think(src, has_effort));
}

// Resolves ServeOptions effort flags, server default effort, and monitor UI effort levels/selection from
// detected template metadata (or native layout when !has_template).
inline StartupEffort resolve_startup_effort(ServeOptions & opts, const TemplateEffortInfo & te, std::string_view src,
                                            bool has_template, const std::string & cli_effort, bool effort_set,
                                            bool reasoning, bool has_renderer) {
    StartupEffort out;
    out.default_effort = cli_effort;
    const bool template_effort = has_template && te.has_effort;
    const bool template_has_max = has_template && te.has_max;
    const bool template_has_medium = has_template ? te.has_medium : true;

    if (template_effort && !opts.keep_high) {
        opts.effort_has_high = te.has_high;
        if (!effort_set) out.default_effort = te.default_effort;
        if (te.verbatim) {
            opts.verbatim_effort = true;
            if (opts.mistral_tools && te.has_max && !te.has_medium) opts.mistral_effort = true;
        }
    }
    if (template_effort && !opts.mistral_effort &&
        src.find("'off'") == std::string_view::npos && src.find("\"off\"") == std::string_view::npos) {
        opts.effort_no_off = true;
    }

    if (opts.verbatim_effort) {
        out.efforts = (opts.mistral_effort || !template_has_medium)
            ? std::vector<std::string>{"low", "high"}
            : std::vector<std::string>{"low", "medium", "high"};
        if (template_has_max || opts.mistral_effort) out.efforts.push_back("max");

        out.mon_effort = out.default_effort;
        if (opts.mistral_effort) {
            if (!normalize_mistral_effort(out.mon_effort, reasoning, effort_set).empty()) out.mon_effort = "high";
        } else if (!template_has_medium && out.mon_effort == "medium") {
            out.mon_effort = (template_effort && !te.default_effort.empty()) ? te.default_effort
                                                                             : (template_has_max ? "max" : "high");
        }
        if (!out.efforts.empty() &&
            std::find(out.efforts.begin(), out.efforts.end(), out.mon_effort) == out.efforts.end() &&
            !te.default_effort.empty() &&
            std::find(out.efforts.begin(), out.efforts.end(), te.default_effort) != out.efforts.end()) {
            out.mon_effort = te.default_effort;
        }
    } else {
        const bool template_has_high = opts.effort_has_high;
        if (template_effort || !has_renderer) {
            out.efforts.push_back("low");
            if (template_has_medium) out.efforts.push_back("medium");
            if (template_has_high) out.efforts.push_back("high");
            out.efforts.push_back("xhigh");
        }
        out.mon_effort = out.default_effort;
        if (out.mon_effort == "minimal") out.mon_effort = "low";
        else if ((out.mon_effort == "high" && !template_has_high) || out.mon_effort == "max") out.mon_effort = "xhigh";
        else if (out.mon_effort == "medium" && !template_has_medium) {
            out.mon_effort = (template_effort && !te.default_effort.empty()) ? te.default_effort
                                                                             : (template_has_high ? "high" : "xhigh");
        }
    }
    return out;
}

}  // namespace tqserve
