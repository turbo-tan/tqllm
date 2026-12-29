#pragma once
#include "monitor.hpp"
#include "tqllm/model.hpp"
#include "tqllm/tokenizer.hpp"
#include "mongrelkv.hpp"
#include "mongrelkv_serve.hpp"
#include "jinja_template.hpp"
#include <third_party/nlohmann/json.hpp>
#include <src/core/debug.hpp>
#include "json_out.hpp"
#include "inkling_tools.hpp"
#include "logprobs_readouts.hpp"
#include "mistral_tools.hpp"
#include "muse_channels.hpp"
#include "thinking_budget.hpp"
#include "readouts.hpp"
#include "tool_opener.hpp"
#include "reply_text.hpp"
#include "vision_expand.hpp"
#include "prompt_cache_encode.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <limits>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <mutex>
#include <random>
#include <string_view>
#include <string>
#include <vector>

namespace tqserve {

// tools_effort_low (requests with tools think at effort low) applies only when the operator named neither --reasoning nor
// --reasoning-effort: a CLI effort is the operator's choice for every request (#235 review, @fdematos)
inline bool tools_effort_low_by_default(bool reasoning_set, bool effort_set) { return !reasoning_set && !effort_set; }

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
    bool keep_high = false;  // Inkling-2: template-native effort levels + Inkling-2 bare-name tool-call extraction
    bool verbatim_effort = false;  // template has its own reasoning_effort levels (e.g. DeepSeek-V4.1 low/medium/high/max/1..100, no xhigh): pass verbatim without changing tool-call parsing
    bool mistral_tools = false;   // Mistral Tekken v15: [TOOL_CALLS]<name>[ARGS]<json> special-token tool calls
    bool mistral_effort = false;  // Mistral NemoChonk: low/high/max effort mapping + validation
    bool effort_no_off = false;   // Jinja template handles off via enable_thinking=false and rejects reasoning_effort="off"
    bool muse_channels = false;   // Muse-Glimmer-1.5: <|start|>role to=channel<|message|>...<|eom|>/<|eot|>
    // Fail-closed MongrelKV configuration (disabled by default: zero overhead on standard requests).
    tqllm::MongrelKvConfig mongrel_kv;
};
inline ServeOptions & serve_options() {  // set by tqserve's main before the first request
    static ServeOptions o;
    return o;
}
inline int draft_length(bool native_mtp = false, bool adaptive = false) {
    const int d = serve_options().draft_max;
    if (d) return d;
    if (adaptive) return 0;  // the engine picks each step's depth (Inkling-2 DSpark)
    return native_mtp ? 4 : 0;  // --mtp 4: best of depths 1-5 and 7 at 1.6K-51K (.77 3090, 10-13); 0: the drafter's default
}
inline uint32_t repeat_limit() { return serve_options().repeat_limit; }

// Degenerate output guard. Under memory pressure the sampler can pin on one token (">" ...) until max_tokens, which
// looks like a hang from outside. A run of repeat_limit() identical ids ends the request as "length" and is logged.
// device free memory in MB for the repeat-guard log (tqserve installs a CUDA probe; unset in host-only builds)
inline std::function<size_t()> & free_mb_probe() {
    static std::function<size_t()> f;
    return f;
}

struct RepeatGuard {
    uint32_t tok = 0, run = 0;
    size_t seen = 0;
    bool check(const std::vector<uint32_t> & ids) {  // ids: the generated ids so far, growing between calls
        const uint32_t limit = repeat_limit();
        if (!limit) return false;
        for (; seen < ids.size(); ++seen) {
            if (seen && ids[seen] == tok) ++run;
            else tok = ids[seen], run = 1;
            if (run >= limit) {
                const auto & probe = free_mb_probe();
                if (probe) fprintf(stderr, "tqserve: repeat guard: token %u repeated %u times after %zu generated (device free %zu MB)\n",
                                   tok, run, ids.size(), probe());
                else fprintf(stderr, "tqserve: repeat guard: token %u repeated %u times after %zu generated\n", tok, run, ids.size());
                return true;
            }
        }
        return false;
    }
};

inline std::string trim(const std::string & x) {
    const auto a = x.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    return x.substr(a, x.find_last_not_of(" \t\r\n") - a + 1);
}

inline std::string json_error(const std::string & message, const char * type = "invalid_request_error") {
    std::string out = "{\"error\":{\"message\":";
    jstr(out, message);
    out += ",\"type\":\"" + std::string(type) + "\"}}";
    return out;
}

// Sampling for requests that set none (--temperature (alias --temp) / --top-p / --top-k / --presence-penalty). Agents such
// as Codex send no temperature;
// greedy decoding (the default) can repeat itself on repetitive output, so `tqllm launch` sets the model's recommended values.
struct SamplingDefaults {
    float temperature = 0.f, top_p = 1.f;
    int top_k = 0;
    float presence_penalty = 0.f;  // Qwen: 1.5 against phrase loops in long sampled thinking
    float repeat_penalty = 1.f;     // --repeat-penalty (LM Studio / llama.cpp; 1 = off), last 64 output tokens
    float frequency_penalty = 0.f;  // --frequency-penalty: logit - penalty x count in the last 64 output tokens
};
inline SamplingDefaults & sampling_defaults() {
    static SamplingDefaults d;
    return d;
}

// --lora adapters (ids in load order) and the scales requests without a "lora" field run with (POST /lora-adapters).
// A tqSense model's causal modes are adapters too (ids 0 .. in file order, before the --lora files); a request picks one
// with "mode" (apply_mode), and its embedding modes serve POST /v1/embeddings.
struct LoraDefaults {
    std::mutex mu;
    std::vector<std::string> paths;
    std::vector<float> scales;
    struct Mode { std::string name; int id = -1; float scale = 1.f; };  // id -1: an embedding mode
    std::vector<Mode> modes;
};
inline LoraDefaults & lora_defaults() {
    static LoraDefaults d;
    return d;
}
// [{"id": N, "scale": S}, ...] (llama.cpp's request and /lora-adapters body) onto `scales`; false + error on a bad entry
inline bool read_lora_list(const tqllm::Json & x, std::vector<float> & scales, std::string & error) {
    if (x.kind != tqllm::Json::Array) {
        error = "lora must be an array of {\"id\": N, \"scale\": S}";
        return false;
    }
    for (const auto & e : x.arr) {
        const auto * id = e.kind == tqllm::Json::Object ? e.get("id") : nullptr;
        const auto * sc = e.kind == tqllm::Json::Object ? e.get("scale") : nullptr;
        if (!id || id->kind != tqllm::Json::Number || std::floor(id->num) != id->num || id->num < 0 ||
            id->num >= double(scales.size())) {
            error = "invalid adapter id (" + std::to_string(scales.size()) + " LoRA adapters loaded)";
            return false;
        }
        if (sc && (sc->kind != tqllm::Json::Number || !std::isfinite(sc->num))) {
            error = "LoRA scale must be a number";
            return false;
        }
        scales[size_t(id->num)] = sc ? float(sc->num) : 0.f;
    }
    return true;
}

// "mode": "base" runs every adapter at 0; a causal mode runs its adapter at the mode's scale and the others at 0
inline bool apply_mode(const std::string & mode, std::vector<float> & scales, std::string & error) {
    const auto & ld = lora_defaults();
    std::string names = "base";
    for (const auto & m : ld.modes) names += ", " + m.name;
    if (mode == "base") { std::fill(scales.begin(), scales.end(), 0.f); return true; }
    for (const auto & m : ld.modes) {
        if (m.name != mode) continue;
        if (m.id < 0) { error = "mode \"" + mode + "\" is an embedding mode: POST /v1/embeddings"; return false; }
        std::fill(scales.begin(), scales.end(), 0.f);
        scales[size_t(m.id)] = m.scale;
        return true;
    }
    error = ld.modes.empty() ? "\"mode\" needs a tqSense model (this one has no modes)" : "unknown mode \"" + mode + "\" (modes: " + names + ")";
    return false;
}

// Per tool, the parameters whose JSON schema says string ("string", ["string", "null"], or an enum of strings only): their
// values stay text. Without the schema a value that parses as JSON became JSON, so a string ".44" or "1.10" arrived as a number.
// Thinking for one request: enable_thinking when the request names it; otherwise a named reasoning level other than
// off / none / medium (the default) turns thinking on (Hermes sends reasoning_effort "high" without enable_thinking, and
// Qwen4's template refused it with thinking off); else the server default.
inline bool effort_thinks(bool current, bool thinking_named, bool effort_named, const std::string & effort) {
    if (thinking_named || !effort_named) return current;
    if (effort == "off" || effort == "none") return false;
    return effort == "medium" ? current : true;
}
inline std::map<std::string, std::set<std::string>> tool_string_params(const tqllm::Json & tools) {
    std::map<std::string, std::set<std::string>> out;
    if (tools.kind != tqllm::Json::Array) return out;
    for (const auto & t : tools.arr) {
        const auto * fn = t.kind == tqllm::Json::Object ? t.get("function") : nullptr;
        const auto * name = fn && fn->kind == tqllm::Json::Object ? fn->get("name") : nullptr;
        const auto * params = fn && fn->kind == tqllm::Json::Object ? fn->get("parameters") : nullptr;
        const auto * props = params && params->kind == tqllm::Json::Object ? params->get("properties") : nullptr;
        if (!name || name->kind != tqllm::Json::String || !props || props->kind != tqllm::Json::Object) continue;
        for (const auto & [key, sch] : props->obj) {
            if (sch.kind != tqllm::Json::Object) continue;
            bool is_string = false;
            if (const auto * ty = sch.get("type")) {
                if (ty->kind == tqllm::Json::String) is_string = ty->str == "string";
                else if (ty->kind == tqllm::Json::Array) {
                    bool any = false, other = false;
                    for (const auto & x : ty->arr)
                        if (x.kind == tqllm::Json::String && x.str == "string") any = true;
                        else if (!(x.kind == tqllm::Json::String && x.str == "null")) other = true;
                    is_string = any && !other;
                }
            } else if (const auto * en = sch.get("enum"); en && en->kind == tqllm::Json::Array && !en->arr.empty()) {
                is_string = std::all_of(en->arr.begin(), en->arr.end(), [](const tqllm::Json & x) { return x.kind == tqllm::Json::String; });
            }
            if (is_string) out[name->str].insert(key);
        }
    }
    return out;
}
struct ChatRequest {
    std::shared_ptr<Monitor::Request> observation;  // server-owned counters; never parsed from client JSON
    std::function<bool()> is_cancelled;             // server-owned disconnect check; never parsed from client JSON
    std::string prompt_text;
    std::vector<std::pair<size_t, size_t>> literal_ranges;
    std::vector<uint32_t> prompt_ids;  // /v1/completions "prompt" given as token ids (OpenAI): used as they are
    std::vector<std::string> stop;
    uint32_t max_tokens = 64;
    uint32_t asked_max_tokens = 0;  // the request's own max_tokens when the server cap (--max-tokens) lowered it (#164)
    bool chat = true;
    bool tools = false;  // tool schemas were rendered: parse <tool_call> blocks in the output
    std::map<std::string, std::set<std::string>> string_params;  // per tool: parameters the schema types as strings
    std::map<std::string, std::set<std::string>> no_py_bool_params;  // per tool: parameters where True/False must stay text
    bool thinking = false;  // prompt opens a <think> block: split the output into reasoning_content / content
    bool mistral_may_think = false;  // Mistral [/INST] prompt where model may emit [THINK]...[/THINK]
    std::string reasoning_effort;  // resolved reasoning effort ("low", "medium", "high", "xhigh", ...)
    bool answer_open = false;  // the prompt opened the answer message (think_off_ends_at_close): think_close ends the reply
    // reasoning budget, llama.cpp semantics: -1 unlimited, 0 end thinking immediately, N > 0 at most N thinking tokens, then the
    // message + end-of-thinking tag are forced and the answer continues. budget_set / message_set: the request named them
    // (otherwise the server defaults apply).
    int32_t thinking_budget = -1;
    bool budget_set = false;
    bool auto_budget = false;
    std::string budget_message;
    bool message_set = false;
    float temperature = sampling_defaults().temperature;  // 0 = greedy (TQLLM samples from the exact top-16 logits)
    float top_p = sampling_defaults().top_p;
    int top_k = sampling_defaults().top_k;
    float presence_penalty = sampling_defaults().presence_penalty;  // sampling only: logit - penalty, last 64 output tokens
    float repeat_penalty = sampling_defaults().repeat_penalty;      // sampling only: repeat_penalty / repetition_penalty
    float frequency_penalty = sampling_defaults().frequency_penalty;
    uint64_t seed = 0;
    std::vector<float> lora;  // scale per --lora adapter for this request (empty: none loaded)
    std::string mode;         // the tqSense mode it named ("": none)
    // logprobs of the first generated token: -1 none, else the number of most likely alternatives (OpenAI top_logprobs);
    // logprob_ids: also these tokens' logprobs (tqLLM extension "logprob_token_ids": an option-code readout)
    int top_logprobs = -1;
    std::vector<uint32_t> logprob_ids;
    std::vector<Readout> readouts;  // tqSense readouts (readouts.hpp): next-token log-probs at prompt positions, one prefill
    // "prompt": [[ids], ...]: several prompts in one call, each with its readouts (tqserve runs them back to back)
    std::vector<std::vector<uint32_t>> batch_prompts;
    std::vector<std::vector<Readout>> batch_readouts;
    bool ignore_eos = false;  // decode to max_tokens through end-of-sequence tokens (vLLM / llama.cpp field)
    bool stream = false;  // SSE (chat.completion.chunk / text_completion chunks, final usage + timings, [DONE])
    std::vector<std::string> images;  // image_url parts in prompt order (data: URIs)
    bool return_token_ids = false;  // add the generated token ids to the response (choices[0].token_ids)
    int continuation = 0;  // server-owned: thinking budget phase (1 / 2, Engine::set_continuation), never parsed
    std::shared_ptr<const int> budget_hold;  // server-owned: the same in both phases of one chat (Scheduler::BudgetScope)
    // Normative sec. 5 cache-salt isolation (standard "mongrelkv:*" spoof escaped; MongrelKV pinned to "mongrelkv:<sha256>").
    std::string cache_salt;
    std::optional<tqllm::MongrelKvVerifiedPage> mongrel_kv;
    bool ok = false;
    std::string error;
};

inline bool read_token_count(const tqllm::Json * value, uint32_t & out) {
    if (!value || value->kind != tqllm::Json::Number || !std::isfinite(value->num) || value->num < 0 ||
        value->num > std::numeric_limits<uint32_t>::max()) return false;
    out = static_cast<uint32_t>(value->num);
    return true;
}

// Text of a message; image_url parts render as the chat template's placeholder and their URLs go to `images`
// (null: images are not allowed here).
inline bool read_content(const tqllm::Json & content, std::string & out, std::vector<std::string> * images = nullptr) {
    if (content.kind == tqllm::Json::String) {
        out = content.str;
        return true;
    }
    if (content.kind != tqllm::Json::Array) return false;
    for (const auto & part : content.arr) {
        if (part.kind != tqllm::Json::Object) continue;
        const auto * type = part.get("type");
        const auto * text = part.get("text");
        if (type && type->kind == tqllm::Json::String && type->str == "text" && text && text->kind == tqllm::Json::String)
            out += text->str;
        auto image_placeholder = []() -> std::string {
#if TQLLM_WITH_CUDA
            if (auto * v = vision(); v && v->enc) {
                const char * pad = v->enc->pad_token();
                if (std::strcmp(pad, "<|image_pad|>") != 0) {
                    const char * st = v->enc->image_start_token();
                    const char * et = v->enc->image_end_token();
                    return std::string(st ? st : "") + pad + std::string(et ? et : "");
                }
            }
#endif
            return "<|vision_start|><|image_pad|><|vision_end|>";
        };
        const auto * iu = part.get("image_url");
        if (type && type->kind == tqllm::Json::String && type->str == "image_url" && iu) {
            const auto * url = iu->kind == tqllm::Json::Object ? iu->get("url") : iu;
            if (!images || !url || url->kind != tqllm::Json::String) return false;
            images->push_back(url->str);
            out += image_placeholder();
        } else if (type && type->kind == tqllm::Json::String &&
                   (type->str == "input_image" || type->str == "image")) {
            const tqllm::Json * url = nullptr;
            if (iu) url = (iu->kind == tqllm::Json::Object) ? iu->get("url") : iu;
            else if (const auto * u = part.get("url")) url = u;
            else if (const auto * im = part.get("image")) url = im;
            if (!url || url->kind != tqllm::Json::String || !images) return false;
            images->push_back(url->str);
            out += image_placeholder();
        }
    }
    return true;
}

// Drops an incomplete UTF-8 sequence at the end of a string (a budget can cut a multi-byte character in half).
inline std::string trim_incomplete_utf8(std::string s) {
    size_t n = s.size(), i = n;
    int back = 0;
    while (i > 0 && back < 4 && (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80) { --i; ++back; }
    if (i > 0) {
        const unsigned char lead = static_cast<unsigned char>(s[i - 1]);
        const int need = lead >= 0xF0 ? 3 : lead >= 0xE0 ? 2 : lead >= 0xC0 ? 1 : 0;
        if (need > back) s.resize(i - 1);  // lead byte without all its continuation bytes
    }
    return s;
}

// Optional prompt renderer (llama.cpp --jinja style): renders messages / tools / template kwargs with a Jinja chat template
// instead of the native Qwen layout. Set by tqserve when --jinja or --chat-template-file is given.
// Thinking off with a template that opens the thinking block whatever enable_thinking says (GLM-5.3-Flash ends the
// prompt with <|assistant|><think>): close it, as the template writes an earlier turn without reasoning (<think></think>),
// so the reply is the answer. Nothing for a template that closes the block itself (Qwen) or opens none.
inline std::string close_open_thinking(const std::string & prompt) {
    const auto & open = serve_options().think_open;
    size_t end = prompt.size();
    while (end > 0 && (prompt[end - 1] == '\n' || prompt[end - 1] == ' ')) --end;
    if (open.empty() || end < open.size() || prompt.compare(end - open.size(), open.size(), open) != 0) return {};
    return serve_options().think_close;
}
using PromptRenderer = std::function<RenderedPrompt(const tqllm::Json & messages, const tqllm::Json * tools, const tqllm::Json & kwargs)>;

inline ChatRequest parse_request(const std::string & body, uint32_t default_max_tokens, const std::string & system,
                                bool chat_endpoint, bool reasoning = false, const std::string & default_effort = "xhigh",
                                const PromptRenderer * renderer = nullptr, const tqllm::Json * default_kwargs = nullptr,
                                const std::string & header_tenant_id = {}) {
    ChatRequest req;
    req.chat = chat_endpoint;
    try {
        const auto root = tqllm::parse_json(body);
        if (root.kind != tqllm::Json::Object) {
            req.error = "request body must be a JSON object";
            return req;
        }

        const auto * stream = root.get("stream");
        req.stream = stream && stream->kind == tqllm::Json::Bool && stream->num != 0;
        const auto * ieos = root.get("ignore_eos");
        req.ignore_eos = ieos && ieos->kind == tqllm::Json::Bool && ieos->num != 0;
        const auto * rti = root.get("return_token_ids");
        req.return_token_ids = rti && rti->kind == tqllm::Json::Bool && rti->num != 0;

        {  // runtime LoRA: the defaults, or the request's list (llama.cpp: adapters it does not name run at 0)
            auto & ld = lora_defaults();
            std::lock_guard<std::mutex> lk(ld.mu);
            req.lora = ld.scales;
        }
        if (const auto * x = root.get("lora"); x && x->kind != tqllm::Json::Null) {
            std::fill(req.lora.begin(), req.lora.end(), 0.f);
            if (!read_lora_list(*x, req.lora, req.error)) return req;
        }
        if (const auto * x = root.get("mode"); x && x->kind != tqllm::Json::Null) {
            if (x->kind != tqllm::Json::String) { req.error = "\"mode\" must be a string"; return req; }
            if (const auto * l = root.get("lora"); l && l->kind != tqllm::Json::Null) { req.error = "give \"mode\" or \"lora\", not both"; return req; }
            if (!apply_mode(x->str, req.lora, req.error)) return req;
            req.mode = x->str;
        }
        {  // logprobs (first generated token only): chat "logprobs": true + "top_logprobs": k; completions "logprobs": k
            const auto * lp = root.get("logprobs");
            const auto * tl = root.get("top_logprobs");
            const auto * ids = root.get("logprob_token_ids");
            auto count = [&](const tqllm::Json * v, const char * key, int & out) {
                if (v->kind != tqllm::Json::Number || v->num < 0 || v->num > 20 || std::floor(v->num) != v->num) {
                    req.error = std::string("\"") + key + "\" must be an integer from 0 to 20"; return false;
                }
                out = int(v->num);
                return true;
            };
            if (lp && lp->kind == tqllm::Json::Bool && lp->num != 0) req.top_logprobs = 0;
            else if (lp && lp->kind == tqllm::Json::Number && !count(lp, "logprobs", req.top_logprobs)) return req;
            if (tl && tl->kind != tqllm::Json::Null) {
                if (req.top_logprobs < 0) { req.error = "\"top_logprobs\" needs \"logprobs\": true"; return req; }
                if (!count(tl, "top_logprobs", req.top_logprobs)) return req;
            }
            if (ids && ids->kind != tqllm::Json::Null) {
                if (ids->kind != tqllm::Json::Array || ids->arr.size() > 4096) { req.error = "\"logprob_token_ids\" must be an array of up to 4096 token ids"; return req; }
                for (const auto & v : ids->arr) {
                    if (v.kind != tqllm::Json::Number || v.num < 0 || v.num > 4294967295.0 || std::floor(v.num) != v.num) {
                        req.error = "\"logprob_token_ids\" must hold token ids"; return req;
                    }
                    req.logprob_ids.push_back(uint32_t(v.num));
                }
                req.top_logprobs = std::max(req.top_logprobs, 0);
            }
            if (req.top_logprobs >= 0 && req.stream) { req.error = "logprobs are returned without \"stream\" only"; return req; }
        }

        auto num = [&](const char * key, double & v) {
            if (const auto * x = root.get(key); x && x->kind == tqllm::Json::Number) { v = x->num; return true; }
            return false;
        };
        double tv = 0;
        if (num("temperature", tv)) req.temperature = float(tv);
        if (num("presence_penalty", tv)) req.presence_penalty = float(tv);
        if (num("frequency_penalty", tv)) req.frequency_penalty = float(tv);
        if (num("repetition_penalty", tv)) req.repeat_penalty = float(tv);  // vLLM / transformers name
        if (num("repeat_penalty", tv)) req.repeat_penalty = float(tv);      // llama.cpp / LM Studio / Ollama name
        if (num("top_p", tv)) req.top_p = float(tv);
        if (const auto * x = root.get("top_k"); x && x->kind != tqllm::Json::Null) {
            if (x->kind != tqllm::Json::Number || !std::isfinite(x->num) || x->num < 0 ||
                x->num > std::numeric_limits<int>::max() || std::floor(x->num) != x->num) {
                req.error = "top_k must be a non-negative integer no greater than INT_MAX";
                return req;
            }
            req.top_k = int(x->num);
        }
        if (const auto * x = root.get("seed"); x && x->kind != tqllm::Json::Null) {
            // JSON numbers are binary64: accept only the range with exact integer representation.
            constexpr double max_seed = 9007199254740991.0;
            if (x->kind != tqllm::Json::Number || !std::isfinite(x->num) || x->num < 0 ||
                x->num > max_seed || std::floor(x->num) != x->num) {
                req.error = "seed must be an integer from 0 to 9007199254740991";
                return req;
            }
            req.seed = uint64_t(x->num);
        } else if (req.temperature > 0.f) {
            req.seed = std::random_device{}();  // sampling without a seed: a fresh one per request (llama.cpp), so a retry is not a replay
        }
        const auto * max_tokens = root.get("max_tokens");
        if (!max_tokens) max_tokens = root.get("max_completion_tokens");
        if (max_tokens && !read_token_count(max_tokens, req.max_tokens)) {
            req.error = "max_tokens must be a non-negative integer";
            return req;
        }
        if (!max_tokens || req.max_tokens == 0) req.max_tokens = default_max_tokens;  // omitted (Codex never sends it): server default
        if (req.max_tokens > default_max_tokens) req.asked_max_tokens = req.max_tokens;  // logged by tqserve, not silent (#164)
        req.max_tokens = std::min(req.max_tokens, default_max_tokens);

        if (const auto * stop = root.get("stop")) {
            if (stop->kind == tqllm::Json::String) req.stop.push_back(stop->str);
            else if (stop->kind == tqllm::Json::Array) {
                for (const auto & item : stop->arr) {
                    if (item.kind != tqllm::Json::String) {
                        req.error = "stop array entries must be strings";
                        return req;
                    }
                    req.stop.push_back(item.str);
                }
            } else {
                req.error = "stop must be a string or an array of strings";
                return req;
            }
        }

        const auto * mk_top = root.get("mongrel_kv");
        const auto * mk_top_handle = root.get("mongrel_kv_page_handle");
        const bool has_mongrel_kv =
            (mk_top && mk_top->kind != tqllm::Json::Null) ||
            (mk_top_handle && mk_top_handle->kind != tqllm::Json::Null);
        const bool mk_explicit_thinking = has_mongrel_kv && mongrelkv_json_explicitly_enables_thinking(root);
        auto finalize_cache_and_mongrel_kv = [&]() -> bool {
            return mongrelkv_finalize_request(
                root, serve_options().mongrel_kv, system, chat_endpoint, mk_explicit_thinking, req, header_tenant_id);
        };

        if (chat_endpoint) {
            const auto * messages = root.get("messages");
            if (!messages || messages->kind != tqllm::Json::Array || messages->arr.empty()) {
                req.error = "messages must be a non-empty array";
                return req;
            }
            std::string system_text = system;
            size_t first_message = 0;
            if (messages->arr.front().kind == tqllm::Json::Object) {
                const auto * role = messages->arr.front().get("role");
                const auto * content = messages->arr.front().get("content");
                std::string text;
                if (role && role->kind == tqllm::Json::String && role->str == "system" && content && read_content(*content, text)) {
                    system_text = text;
                    first_message = 1;
                }
            }
            // Thinking and reasoning effort, as the Qwen3.8 chat template: enable_thinking (chat_template_kwargs) overrides
            // the server default; reasoning_effort (top level or chat_template_kwargs) defaults to the server's
            // --reasoning-effort (xhigh) when thinking
            req.thinking = reasoning;
            for (const auto * src : {&root, root.get("chat_template_kwargs")}) {  // budget fields (top level or kwargs)
                if (!src || src->kind != tqllm::Json::Object) continue;
                // llama.cpp names first (reasoning_budget_tokens; thinking_budget_tokens is its Anthropic-style name), then ours
                for (const char * key : {"reasoning_budget_tokens", "thinking_budget_tokens", "thinking_budget", "reasoning_budget"})
                    if (const auto * b = src->get(key); b && b->kind == tqllm::Json::Number && b->num >= -1) {
                        if (b->num > std::numeric_limits<int32_t>::max()) {
                            req.error = std::string("\"") + key + "\" must be at most 2147483647"; return req;
                        }
                        req.thinking_budget = static_cast<int32_t>(b->num);
                        req.budget_set = true;
                        break;
                    }
                if (const auto * m = src->get("reasoning_budget_message"); m && m->kind == tqllm::Json::String) {
                    req.budget_message = m->str;
                    req.message_set = true;
                }
            }
            const auto * rkw = root.get("chat_template_kwargs");
            const auto * rkw_obj = (rkw && rkw->kind == tqllm::Json::Object) ? rkw : nullptr;
            const auto * root_eff = root.get("reasoning_effort");
            const auto * rkw_eff = rkw_obj ? rkw_obj->get("reasoning_effort") : nullptr;
            const auto * req_eff = rkw_eff ? rkw_eff : root_eff;  // chat_template_kwargs wins over top-level
            std::string effort = default_effort;
            bool thinking_named = false, effort_named = false;
            if (rkw_obj) {
                if (const auto * et = rkw_obj->get("enable_thinking"); et && et->kind == tqllm::Json::Bool) {
                    req.thinking = et->num != 0;
                    thinking_named = true;
                }
            }
            const bool verbatim = serve_options().keep_high || serve_options().verbatim_effort;
            if (serve_options().mistral_effort && req_eff && req_eff->kind != tqllm::Json::String && req_eff->kind != tqllm::Json::Null) { req.error = "reasoning_effort must be low, high or max"; return req; }
            const bool request_num_effort = verbatim && req_eff && req_eff->kind == tqllm::Json::Number;
            if (req_eff && req_eff->kind == tqllm::Json::String) effort = req_eff->str, effort_named = true;
            // a request that names a thinking level (low / high / xhigh ...) and does not say enable_thinking asks to think
            if (request_num_effort) {
                if (!thinking_named) req.thinking = (req_eff->num > 0);
            } else {
                req.thinking = effort_thinks(req.thinking, thinking_named, effort_named, effort);
            }
            // a request with tools thinks at effort low when thinking is on only by the template's default (3.3, 9df4cf360);
            // naming the effort sends it to the template like a request's own level
            if (serve_options().tools_effort_low && req.thinking && !thinking_named && !effort_named && !request_num_effort)
                if (const auto * t = root.get("tools"); t && t->kind == tqllm::Json::Array && !t->arr.empty()) {
                    effort = "low";
                    effort_named = true;
                }
            if (serve_options().mistral_effort && !effort_named && !(thinking_named && !req.thinking) && default_kwargs && default_kwargs->kind == tqllm::Json::Object)
                if (const auto * de = default_kwargs->get("reasoning_effort"); de && de->kind == tqllm::Json::String) effort = de->str, effort_named = true;
            if (serve_options().mistral_effort) {
                if (!(req.error = normalize_mistral_effort(effort, req.thinking, effort_named)).empty()) return req;
            } else if (!verbatim) {  // the native Qwen levels; verbatim: the template's own levels, passed unchanged
                if (effort == "minimal") effort = "low";
                if (effort == "none") effort = "off";
                if (effort == "high" || effort == "max") effort = "xhigh";
            }
            if (has_mongrel_kv && !mk_explicit_thinking && req.thinking_budget <= 0 && !req.auto_budget) {
                // Force thinking explicitly disabled on thinking-by-default servers when MongrelKV
                // is attached without an explicit caller thinking request.
                req.thinking = false;
                req.thinking_budget = 0;
                req.auto_budget = false;
                effort = "off";
                effort_named = false;
            }
            req.reasoning_effort = effort;
            std::string effort_text;
            if (req.thinking && !verbatim) {
                if (effort == "xhigh")
                    effort_text = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
                                  "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and "
                                  "clarity in the final answer.";
                else if (effort == "low")
                    effort_text = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to "
                                  "the conclusion without unnecessary elaboration.";
                else if (effort != "medium") {
                    req.error = "reasoning_effort must be low, medium or xhigh";
                    return req;
                }
            }
            const auto * tools = root.get("tools");
            if (renderer && *renderer) {  // Jinja chat template: server default kwargs, then the request's, then enable_thinking
                tqllm::Json kw;
                kw.kind = tqllm::Json::Object;
                auto put = [&](const std::string & k, const tqllm::Json & v) {
                    for (auto & [key, val] : kw.obj)
                        if (key == k) { val = v; return; }
                    kw.obj.push_back({k, v});
                };
                if (default_kwargs && default_kwargs->kind == tqllm::Json::Object)
                    for (const auto & [k, v] : default_kwargs->obj) put(k, v);
                if (const auto * rk = root.get("chat_template_kwargs"); rk && rk->kind == tqllm::Json::Object)
                    for (const auto & [k, v] : rk->obj) put(k, v);
                // the resolved effort (minimal/high/max mapped as above): the request's (top level or kwargs) first, then
                // the server's --chat-template-kwargs, then --reasoning-effort when thinking is on. Skipping the default
                // effort when thinking is off avoids conflicts in templates that forbid enable_thinking=false with an
                // active reasoning_effort (e.g. Qwen4).
                const bool server_kwargs_effort = default_kwargs && default_kwargs->kind == tqllm::Json::Object &&
                                                  default_kwargs->get("reasoning_effort");
                const bool verbatim_req = verbatim && !serve_options().mistral_effort && req_eff &&
                                          (req_eff->kind == tqllm::Json::Number || req_eff->kind == tqllm::Json::String);
                if (verbatim_req) {
                    put("reasoning_effort", *req_eff);
                } else if (serve_options().mistral_effort ||
                           ((effort_named || (!server_kwargs_effort && req.thinking)) &&
                            (verbatim || !(effort_named && effort == "medium")) &&
                            (req.thinking || (effort == "off" && !serve_options().effort_no_off)))) {
                    tqllm::Json ev;
                    ev.kind = tqllm::Json::String;
                    ev.str = effort;
                    put("reasoning_effort", ev);
                }
                // the request's chat_template_kwargs were copied above as they came, so its "medium" is still there: drop
                // it too, or Qwen4's template raises "Unexpected reasoning effort medium" (tqChat sends the level there)
                if ((!verbatim && effort_named && effort == "medium") ||
                    (serve_options().effort_no_off && (effort == "off" || effort == "none"))) {
                    kw.obj.erase(std::remove_if(kw.obj.begin(), kw.obj.end(), [](const auto & p) { return p.first == "reasoning_effort"; }),
                                 kw.obj.end());
                    // only the request's medium is dropped: the operator's --chat-template-kwargs effort stays the default
                    if (!serve_options().effort_no_off && default_kwargs && default_kwargs->kind == tqllm::Json::Object)
                        if (const auto * d = default_kwargs->get("reasoning_effort")) put("reasoning_effort", *d);
                }
                tqllm::Json th;
                th.kind = tqllm::Json::Bool;
                th.num = req.thinking ? 1 : 0;
                put("enable_thinking", th);
                // Muse picks the recipient itself when it has tools, so think_off cannot close its reasoning. Its template knows
                // no enable_thinking and falls back to the highest level: ask for the lowest one.
                if (serve_options().muse_channels && serve_options().think_off_without_tools && !req.thinking && tools &&
                    tools->kind == tqllm::Json::Array && !tools->arr.empty()) {
                    tqllm::Json low;
                    low.kind = tqllm::Json::String;
                    low.str = "low";
                    put("reasoning_effort", low);
                }
                tqllm::Json msgs = *messages;
                if (!system.empty() && !(msgs.arr.front().kind == tqllm::Json::Object && msgs.arr.front().get("role") &&
                                         msgs.arr.front().get("role")->str == "system")) {
                    tqllm::Json sm;
                    sm.kind = tqllm::Json::Object;
                    tqllm::Json r, c;
                    r.kind = c.kind = tqllm::Json::String;
                    r.str = "system";
                    c.str = system;
                    sm.obj = {{"role", r}, {"content", c}};
                    msgs.arr.insert(msgs.arr.begin(), sm);
                }
                // the template renders the image placeholders; the URLs must still reach the image path, in prompt order
                for (const auto & m : msgs.arr) {
                    const auto * role = m.kind == tqllm::Json::Object ? m.get("role") : nullptr;
                    const auto * content = m.kind == tqllm::Json::Object ? m.get("content") : nullptr;
                    if (!content || content->kind != tqllm::Json::Array) continue;
                    std::string unused;
                    const bool allows_images = role && role->kind == tqllm::Json::String &&
                                               (role->str == "user" || role->str == "tool");
                    if (!read_content(*content, unused, allows_images ? &req.images : nullptr)) {
                        req.error = "image_url parts are allowed in user and tool messages only";
                        return req;
                    }
                }
                req.tools = tools && tools->kind == tqllm::Json::Array && !tools->arr.empty();
                if (req.tools) {
                    req.string_params = tool_string_params(*tools);
                    req.no_py_bool_params = tool_no_py_bool_params(*tools);
                }
                auto rendered = (*renderer)(msgs, req.tools ? tools : nullptr, kw);
                req.prompt_text = std::move(rendered.text);
                req.literal_ranges = std::move(rendered.literal_ranges);
                const bool mistral_keep_thinking = serve_options().mistral_tools && serve_options().mistral_effort && effort != "low";
                if (!req.thinking && !mistral_keep_thinking && !(req.tools && serve_options().think_off_without_tools)) {
                    if (serve_options().muse_channels) {
                        static constexpr std::string_view kMsgTok = "<|message|>";
                        if (!serve_options().think_off.empty() &&
                            (req.prompt_text.size() < kMsgTok.size() ||
                             req.prompt_text.compare(req.prompt_text.size() - kMsgTok.size(), kMsgTok.size(), kMsgTok) != 0)) {
                            req.prompt_text += serve_options().think_off;
                        }
                    } else {
                        req.prompt_text += serve_options().think_off.empty() ? close_open_thinking(req.prompt_text) : serve_options().think_off;
                        req.answer_open = !serve_options().think_off.empty() && serve_options().think_off_ends_at_close;
                    }
                }
                if (serve_options().mistral_tools && close_open_thinking(req.prompt_text).empty())
                    req.mistral_may_think = req.thinking || mistral_keep_thinking, req.thinking = false;
                if (!finalize_cache_and_mongrel_kv()) return req;
                req.ok = true;
                return req;
            }
            if (tools && tools->kind == tqllm::Json::Array && !tools->arr.empty()) {  // Qwen3.5 chat template layout
                req.tools = true;
                req.prompt_text = "<|im_start|>system\n" + (effort_text.empty() ? std::string() : effort_text + "\n\n") +
                                  "# Tools\n\nYou have access to the following functions:\n\n<tools>";
                for (const auto & tool : tools->arr) req.prompt_text += "\n" + dump(tool);
                req.prompt_text +=
                    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
                    "<think>\nBrief explanation of tool call\n</think>\n"
                    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
                    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
                    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
                    "- You can use the <think></think> block to plan your next tool call OR to synthesize data and formulate your "
                    "final response to the user.\n"
                    "- ALL explanation and reasoning MUST be placed strictly inside the <think></think> block.\n"
                    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested "
                    "within <tool_call></tool_call> XML tags.\n"
                    "- If you choose to call a tool, you MUST output the <tool_call> block IMMEDIATELY after thinking, with NO "
                    "conversational text before it.\n"
                    "- The <tool_call> and <function> tags MUST be at the very beginning of a new line, with NO spaces or "
                    "indentation before them.\n"
                    "- To call multiple functions, output a separate, completely closed <tool_call></tool_call> block for EACH "
                    "function. Do NOT nest <tool_call> blocks.\n"
                    "- If you have all necessary data, provide your final answer directly to the user without any tool call.\n"
                    "</IMPORTANT>";
                if (!trim(system_text).empty()) req.prompt_text += "\n\n" + trim(system_text);
                req.prompt_text += "<|im_end|>\n";
            } else if (!trim(system_text).empty()) {
                req.prompt_text = "<|im_start|>system\n" + (effort_text.empty() ? std::string() : effort_text + "\n\n") +
                                  trim(system_text) + "<|im_end|>\n";
            } else if (!effort_text.empty()) {
                req.prompt_text = "<|im_start|>system\n" + effort_text + "<|im_end|>\n";
            }
            // Chat-template parity with froggeric v22 (TQ3_4S-v2's embedded template): past reasoning is kept unless
            // preserve_thinking / preserve_reasoning is false, then only after the last real user query
            bool preserve = true;
            if (const auto * kw = root.get("chat_template_kwargs"); kw && kw->kind == tqllm::Json::Object) {
                for (const char * key : {"preserve_thinking", "preserve_reasoning"})
                    if (const auto * v = kw->get(key); v && v->kind == tqllm::Json::Bool) { preserve = v->num != 0; break; }
            }
            const size_t n_msgs = messages->arr.size() - first_message;
            size_t last_query = n_msgs > 51 ? n_msgs - 1 : 0;
            for (size_t i = messages->arr.size(); i-- > first_message;) {
                const auto & m = messages->arr[i];
                const auto * r = m.get("role");
                const auto * c = m.get("content");
                std::string t;
                std::vector<std::string> ignored;
                if (!r || r->kind != tqllm::Json::String || r->str != "user" || !c || !read_content(*c, t, &ignored)) continue;
                t = trim(t);
                const bool tool_resp = t.rfind("<tool_response>", 0) == 0 && t.size() >= 16 &&
                                       t.compare(t.size() - 16, 16, "</tool_response>") == 0;
                if (!tool_resp) { last_query = i - first_message; break; }
            }
            int tool_failures = 0;
            for (size_t i = first_message; i < messages->arr.size(); ++i) {
                const auto & message = messages->arr[i];
                if (message.kind != tqllm::Json::Object) {
                    req.error = "each message must be an object";
                    return req;
                }
                const auto * role = message.get("role");
                const auto * content = message.get("content");
                const auto * calls = message.get("tool_calls");
                std::string text;
                const bool has_calls = calls && calls->kind == tqllm::Json::Array && !calls->arr.empty();
                const bool null_content = !content || content->kind == tqllm::Json::Null;
                const bool user = role && role->kind == tqllm::Json::String && role->str == "user";
                if (!role || role->kind != tqllm::Json::String || role->str.empty() ||
                    role->str.find_first_of("\r\n") != std::string::npos ||
                    (!(null_content && has_calls) && (!content || !read_content(*content, text, user ? &req.images : nullptr)))) {
                    req.error = "each message needs a role and string or text-array content (images: user messages only)";
                    return req;
                }
                text = trim(text);
                if (role->str == "tool") {  // consecutive tool results share one user turn
                    const auto * prev = i > first_message ? messages->arr[i - 1].get("role") : nullptr;
                    const auto * next = i + 1 < messages->arr.size() ? messages->arr[i + 1].get("role") : nullptr;
                    std::string lower = text;
                    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char ch) { return std::tolower(ch); });
                    const std::string head = lower.substr(0, 80);
                    bool failed = text.size() < 500 && text.find("$ ") == std::string::npos && lower.find("took ") == std::string::npos;
                    if (failed) {
                        failed = false;
                        for (const char * e : {"\"error\":", "error:", "err!", "fatal:", "exception:", "traceback", "command not found",
                                               "invalid syntax", "failed to"})
                            if (head.find(e) != std::string::npos) { failed = true; break; }
                    }
                    tool_failures = failed ? tool_failures + 1 : 0;
                    if (!prev || prev->kind != tqllm::Json::String || prev->str != "tool") req.prompt_text += "<|im_start|>user";
                    req.prompt_text += "\n<tool_response>\n" + text;
                    if (tool_failures >= 2)
                        req.prompt_text += "\n\n\xe2\x9a\xa0\xef\xb8\x8f SYSTEM WARNING: " + std::to_string(tool_failures) +
                                           " consecutive tool errors detected. Your previous approach is incorrect. You MUST use a "
                                           "fundamentally different approach or corrected arguments.";
                    else if (tool_failures == 1)
                        req.prompt_text += "\n\n\xe2\x9a\xa0\xef\xb8\x8f SYSTEM WARNING: The previous tool call returned an error. "
                                           "Diagnose the failure and retry with completely corrected arguments.";
                    req.prompt_text += "\n</tool_response>";
                    if (!next || next->kind != tqllm::Json::String || next->str != "tool") req.prompt_text += "<|im_end|>\n";
                    continue;
                }
                if (role->str == "assistant") {
                    std::string reasoning;
                    for (const char * key : {"reasoning_content", "thinking"})
                        if (const auto * rc = message.get(key); rc && rc->kind == tqllm::Json::String) { reasoning = rc->str; break; }
                    if (const auto end = text.find(serve_options().think_close); end != std::string::npos) {
                        if (reasoning.empty()) {
                            reasoning = text.substr(0, end);
                            if (const auto start = reasoning.rfind(serve_options().think_open); start != std::string::npos)
                                reasoning = reasoning.substr(start + serve_options().think_open.size());
                        }
                        text = trim(text.substr(end + serve_options().think_close.size()));
                    }
                    reasoning = trim(reasoning);
                    if ((preserve || i - first_message > last_query) && !reasoning.empty())
                        req.prompt_text += "<|im_start|>assistant\n<think>\n" + reasoning + "\n</think>\n\n" + text;
                    else
                        req.prompt_text += "<|im_start|>assistant\n" + text;
                    if (has_calls) {
                        for (size_t c = 0; c < calls->arr.size(); ++c) {
                            const tqllm::Json * fn = calls->arr[c].get("function");
                            if (!fn) fn = &calls->arr[c];
                            const auto * name = fn->get("name");
                            const auto * args = fn->get("arguments");
                            req.prompt_text += (c || !text.empty()) ? "\n\n<tool_call>\n<function=" : "<tool_call>\n<function=";
                            req.prompt_text += (name && name->kind == tqllm::Json::String ? name->str : "") + ">\n";
                            tqllm::Json parsed;
                            if (args && args->kind == tqllm::Json::String) {
                                try { parsed = parse_prompt_arguments(args->str); } catch (const std::exception &) {}
                            } else if (args) parsed = *args;
                            for (const auto & [k, v] : parsed.obj)
                                req.prompt_text += "<parameter=" + k + ">\n" +
                                                   (v.kind == tqllm::Json::String ? v.str : dump(v)) + "\n</parameter>\n";
                            req.prompt_text += "</function>\n</tool_call>";
                        }
                    }
                    req.prompt_text += "<|im_end|>\n";
                    continue;
                }
                if (role->str == "user") tool_failures = 0;
                req.prompt_text += "<|im_start|>" + role->str + "\n" + text + "<|im_end|>\n";
            }
            req.prompt_text += "<|im_start|>assistant\n<think>\n";
            if (!req.thinking) req.prompt_text += "\n</think>\n\n";
        } else {
            const auto * prompt = root.get("prompt");
            if (prompt && prompt->kind == tqllm::Json::Array && !prompt->arr.empty() && prompt->arr[0].kind == tqllm::Json::Array) {
                if (!parse_readout_batch(*prompt, root.get("readouts"), req.batch_prompts, req.batch_readouts, req.error)) return req;
                if (req.stream) { req.error = "a list of prompts is answered without \"stream\" only"; return req; }
            } else if (prompt && prompt->kind == tqllm::Json::Array && !prompt->arr.empty()) {  // token ids
                for (const auto & v : prompt->arr) {
                    if (v.kind != tqllm::Json::Number || v.num < 0 || v.num > 4294967295.0 || std::floor(v.num) != v.num) {
                        req.error = "prompt must be a non-empty string or a list of token ids";
                        return req;
                    }
                    req.prompt_ids.push_back(uint32_t(v.num));
                }
            } else if (!prompt || prompt->kind != tqllm::Json::String || prompt->str.empty()) {
                req.error = "prompt must be a non-empty string or a list of token ids";
                return req;
            } else {
                req.prompt_text = prompt->str;
            }
        }
        if (const auto * ro = root.get("readouts"); ro && ro->kind != tqllm::Json::Null && req.batch_prompts.empty()) {
            if (req.stream) { req.error = "readouts are returned without \"stream\" only"; return req; }
            if (!parse_readouts(*ro, req.prompt_ids.size(), req.readouts, req.error)) return req;
        }

        if (!finalize_cache_and_mongrel_kv()) return req;
        req.ok = true;
    } catch (const std::exception & e) {
        req.error = e.what();
    }
    return req;
}

struct ToolCall {
    std::string name, arguments;  // arguments: JSON object text
};

// logprobs of the first generated token (natural log, softmax over the full vocabulary of the logits it was picked from)
struct TokenLogprob {
    uint32_t id = 0;
    double logprob = 0;
    std::string token;  // the decoded piece
};
struct FirstLogprobs {
    bool ok = false;
    TokenLogprob chosen;
    std::vector<TokenLogprob> top, asked;  // top: most likely first; asked: logprob_token_ids in request order
};

struct DecodeResult {
    FirstLogprobs first;
    std::vector<Readout> readouts;            // the request's readouts, answered in readout_lp
    std::vector<std::vector<double>> readout_lp;
    std::string text;
    std::string reasoning;  // thinking text (before </think>) when the request thinks
    bool think_opened = false, think_closed = false;
    bool at_stop_text = false;  // the client's `stop` text cut the reply, not the model
    std::vector<ToolCall> tool_calls;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t completion_tokens = 0;
    std::vector<uint32_t> token_ids, raw_token_ids;  // visible ids (when return_token_ids) / raw ids (continuation phases)
    // engine timings (llama.cpp `timings` fields): prefill / decode wall time, speculative drafts proposed / accepted
    double prefill_ms = 0, decode_ms = 0, queue_ms = -1.0, load_ms = -1.0;
    uint64_t draft_n = 0, draft_accepted = 0;
    std::string finish_reason = "length";
    std::string error;
};

inline void extract_tool_calls(DecodeResult & r, const std::map<std::string, std::set<std::string>> * string_params = nullptr,
                               const std::map<std::string, std::set<std::string>> * no_py_bool_params = nullptr);

// The prompt a chat client's next request most likely begins with: this request's messages plus the reply as it comes
// back (its content and tool calls; its reasoning too when the client returns reasoning), rendered as any request is, up to
// the end of the reply's message. A request that begins with it shares that much with a prefill made in the meantime.
// Empty when the request has no messages or does not render.
inline RenderedPrompt next_prompt_prefix_parts(const std::string & body, const DecodeResult & reply, bool with_reasoning,
                                               uint32_t default_max_tokens, const std::string & system, bool reasoning = false,
                                               const std::string & default_effort = "xhigh", const PromptRenderer * renderer = nullptr,
                                               const tqllm::Json * default_kwargs = nullptr) {
    static const std::string probe = "\x02tqllm-next-turn\x02";  // the next user message: the prefix ends where its message starts
    try {
        auto root = tqllm::parse_json(body);
        tqllm::Json * messages = nullptr;
        for (auto & [k, v] : root.obj)
            if (k == "messages") messages = &v;
        if (!messages || messages->kind != tqllm::Json::Array || messages->arr.empty()) return {};
        auto text = [](const std::string & t) { tqllm::Json j; j.kind = tqllm::Json::String; j.str = t; return j; };
        auto object = [](std::vector<std::pair<std::string, tqllm::Json>> fields) {
            tqllm::Json j; j.kind = tqllm::Json::Object; j.obj = std::move(fields); return j;
        };
        auto answer = object({{"role", text("assistant")}, {"content", text(reply.text)}});
        if (with_reasoning && !reply.reasoning.empty()) answer.obj.push_back({"reasoning_content", text(reply.reasoning)});
        if (!reply.tool_calls.empty()) {
            tqllm::Json calls; calls.kind = tqllm::Json::Array;
            for (const auto & c : reply.tool_calls)
                calls.arr.push_back(object({{"type", text("function")},
                                            {"function", object({{"name", text(c.name)}, {"arguments", text(c.arguments)}})}}));
            answer.obj.push_back({"tool_calls", calls});
        }
        messages->arr.push_back(answer);
        messages->arr.push_back(object({{"role", text("user")}, {"content", text(probe)}}));
        const auto next = parse_request(dump(root), default_max_tokens, system, true, reasoning, default_effort, renderer, default_kwargs);
        const auto at = next.ok ? next.prompt_text.find(probe) : std::string::npos;
        const auto start = at == std::string::npos ? at : next.prompt_text.rfind("<|im_start|>", at);
        if (start == std::string::npos) return {};
        RenderedPrompt out;
        out.text = next.prompt_text.substr(0, start);
        for (const auto & [b, e] : next.literal_ranges) {
            if (b >= start) break;
            const size_t hi = std::min(e, start);
            if (b < hi) out.literal_ranges.emplace_back(b, hi);
        }
        return out;
    } catch (const std::exception &) {
        return {};
    }
}
inline std::string next_prompt_prefix(const std::string & body, const DecodeResult & reply, bool with_reasoning,
                                      uint32_t default_max_tokens, const std::string & system, bool reasoning = false,
                                      const std::string & default_effort = "xhigh", const PromptRenderer * renderer = nullptr,
                                      const tqllm::Json * default_kwargs = nullptr) {
    return next_prompt_prefix_parts(body, reply, with_reasoning, default_max_tokens, system, reasoning,
                                    default_effort, renderer, default_kwargs).text;
}
inline size_t tool_stream_limit(std::string_view t, ToolOpenerScan &scan) {
    if (serve_options().keep_high) return 0;  // Inkling-2: a call starts with its bare name, so the answer streams at the end
    if (serve_options().mistral_tools) return t.size();  // Mistral tool calls open on atomic [TOOL_CALLS] token, never XML/DSML
    return orphan_tool_tail(t.substr(0, scan.scan(t, true).at), true);
}

inline size_t tool_stream_limit(std::string_view t) {
    ToolOpenerScan scan;
    return tool_stream_limit(t, scan);
}

// stats from generate_spec / spec_finish: steps, drafted, accepted, decode us, prefill us
inline void set_timings(DecodeResult & r, const uint64_t * st) {
    r.draft_n = st[1];
    r.draft_accepted = st[2];
    r.decode_ms = double(st[3]) / 1000.0;
    r.prefill_ms = double(st[4]) / 1000.0;
}

inline bool chat_budget_eligible(const ChatRequest & parsed) {
    return parsed.thinking || (parsed.chat && serve_options().mistral_tools && (parsed.mistral_may_think || parsed.budget_set));
}
inline void resolve_thinking_budget(ChatRequest & parsed, int32_t server_budget, const std::string & server_message, uint32_t answer_reserve) {
    resolve_thinking_budget_impl(parsed, server_budget, server_message, answer_reserve, chat_budget_eligible(parsed),
                                 serve_options().think_open, muse_effective_think_close(serve_options(), parsed),
                                 close_open_thinking, serve_options().muse_channels);
}

inline std::string expand_images(const ChatRequest & req, std::vector<uint32_t> & prompt, PreparedImages & images,
                                 tqllm::Model * room = nullptr) {
    return expand_image_urls(req.images, prompt, images, room);
}

// Tokenizes the prompt and sets the generation budget; result.error is set when the request cannot run.
inline std::vector<uint32_t> prepare(const tqllm::Tokenizer & tokenizer, const ChatRequest & req, uint32_t context,
                                     DecodeResult & result, uint32_t & count, PreparedImages * images = nullptr, uint32_t vocab = 0,
                                     tqllm::Model * room = nullptr) {
    auto prompt = !req.prompt_ids.empty()
        ? req.prompt_ids
        : encode_prompt_cached(tokenizer, req.prompt_text, req.literal_ranges.empty() ? nullptr : &req.literal_ranges);
    for (uint32_t id : req.prompt_ids)
        if (vocab && id >= vocab) { result.error = "prompt token id " + std::to_string(id) + " is outside the vocabulary"; return prompt; }
    // MiniMax M3 conditions every sequence on its beginning-of-document token (the chat template's first token); a raw
    // completion without it degenerates from the first token ("def f():" -> garbage such as a CJK numeral, then "2:", ...), so it is added
    if (!req.chat && req.prompt_ids.empty()) {
        if (tokenizer.add_bos() && tokenizer.bos_id() != ~0u && (prompt.empty() || prompt.front() != tokenizer.bos_id()))
            prompt.insert(prompt.begin(), tokenizer.bos_id());
        const uint32_t bod = tokenizer.special_id("]~!b[");
        if (bod != ~0u && (prompt.empty() || prompt.front() != bod)) prompt.insert(prompt.begin(), bod);
    }
    if (!req.images.empty()) {
        result.error = images ? expand_images(req, prompt, *images, room) : "this path does not take images";
        if (!result.error.empty()) return prompt;
    }
    result.prompt_tokens = static_cast<uint32_t>(prompt.size());
    if (prompt.empty()) result.error = "prompt tokenized to an empty sequence";
    // max_tokens is clamped to the room left, minus what a speculative step may write past the last token
    constexpr uint32_t reserve = 64;
    if (!result.error.empty()) return prompt;
    if (prompt.size() + reserve >= context) result.error = "prompt leaves no room for generation in the configured context";
    else count = std::min<uint32_t>(req.max_tokens, context - reserve - static_cast<uint32_t>(prompt.size()));
    return prompt;
}

// Generated ids of the speculative path -> text, finish reason, stop strings, reasoning split, tool calls.
// like vLLM's reasoning parser: the answer is what follows </think>; truncated thinking -> empty answer. </think> is a
// special token (decode() drops it), so the split is on its id. Both decode paths (speculative finish() and plain) use it.
inline bool opens_thinking(const tqllm::Tokenizer & tokenizer, const std::vector<uint32_t> & output) {
    return opens_thinking_tag(tokenizer, serve_options().think_open, output.data(), output.size());
}
// answer_open: the id that ends the reply after the answer message (think_close as one token), -1 otherwise; not when the
// reply opened a thinking message after all (then think_close ends the thinking, the answer follows)
inline int64_t answer_end_id(const tqllm::Tokenizer & tokenizer, const ChatRequest & req) {
    if (!req.answer_open || req.ignore_eos) return -1;
    const auto close = tokenizer.encode(serve_options().think_close);
    return close.size() == 1 ? int64_t(close[0]) : -1;
}
struct AnswerEnd {  // spec loops: the answer message ended (answer_open), so decoding stops
    int64_t id;
    size_t scanned = 0;
    bool reached(const tqllm::Tokenizer & tokenizer, const std::vector<uint32_t> & ids) {
        if (id < 0 || opens_thinking(tokenizer, ids)) return false;
        const auto from = ids.begin() + std::min(scanned, ids.size());
        scanned = ids.size();
        return std::find(from, ids.end(), uint32_t(id)) != ids.end();
    }
};
inline void split_reasoning(const tqllm::Tokenizer & tokenizer, const ChatRequest & req, const std::vector<uint32_t> & output,
                            DecodeResult & result) {
    if (serve_options().muse_channels) {
        split_muse_channels_impl(tokenizer, req, output, result);
        return;
    }
    if (!req.thinking && (req.continuation == 2 || !opens_thinking(tokenizer, output))) return;
    result.think_opened = true;
    const auto think_end = tokenizer.encode(serve_options().think_close);
    const auto at = think_end.size() == 1 ? std::find(output.begin(), output.end(), think_end[0]) : output.end();
    result.think_closed = (at != output.end());
    result.reasoning = trim(tokenizer.decode({output.begin(), at}));
    result.text = at == output.end() ? std::string() : tokenizer.decode({at + 1, output.end()});
    if (const size_t p = mistral_find_earliest_stop(result.text, req.stop); p != std::string::npos)
        result.text.resize(p), result.finish_reason = "stop", result.at_stop_text = true;
    result.text = trim(result.text);
}
inline void finish(const tqllm::Tokenizer & tokenizer, const ChatRequest & req, const std::vector<uint32_t> & gen,
                   DecodeResult & result, uint32_t budget_cut_at = 0, bool engine_cut = false) {
    {
        const size_t lim = (budget_cut_at > 0 && size_t(budget_cut_at) < gen.size()) ? size_t(budget_cut_at) : gen.size();
        std::vector<uint32_t> output;
        result.finish_reason = "length";
        const int64_t end = opens_thinking(tokenizer, gen) ? -1 : answer_end_id(tokenizer, req);
        for (size_t idx = 0; idx < lim; ++idx) {
            const uint32_t tok = gen[idx];
            ++result.completion_tokens;
            if (int64_t(tok) == end) {
                result.finish_reason = "stop";
                break;
            }
            if (tokenizer.is_eog(tok)) {
                if (req.ignore_eos) continue;  // counted, not printed; decoding goes on to max_tokens
                result.finish_reason = "stop";
                break;
            }
            output.push_back(tok);
        }
        // engines that stop at end-of-sequence do not hand the EOS token back: a reply shorter than max_tokens without
        // one stopped there too, unless the repeat guard, the thinking-budget guard or the engine (engine_cut: out of K / V
        // pages) cut it (GB10 27B 11-18)
        if (!budget_cut_at && !engine_cut && result.finish_reason == "length" &&
            stopped_without_eos(gen, req.max_tokens, req.ignore_eos, repeat_limit()))
            result.finish_reason = "stop";
        if (req.return_token_ids) result.token_ids = output;
        if (req.continuation != 0) result.raw_token_ids.assign(gen.begin(), gen.begin() + std::ptrdiff_t(lim));
        result.text = tokenizer.decode(output);
        const std::string pre_stop_finish = result.finish_reason;
        split_reasoning(tokenizer, req, output, result);
        if (!result.think_opened)
            if (const size_t at = mistral_find_earliest_stop(result.text, req.stop); at != std::string::npos)
                result.text.resize(at), result.finish_reason = "stop", result.at_stop_text = true;
        const bool in_stream_budget = serve_options().muse_channels && req.thinking_budget > 0 &&
                                      static_cast<uint32_t>(req.thinking_budget) < req.max_tokens;
        const bool defer_tool = (req.continuation == 1 && pre_stop_finish == "length" &&
                                 (!in_stream_budget || budget_cut_at > 0));
        if (req.tools && (serve_options().mistral_tools || !defer_tool)) {
            if (serve_options().mistral_tools)
                (void)apply_mistral_tool_calls(tokenizer, output, serve_options().think_close, req.stop, pre_stop_finish, defer_tool, result, pre_stop_finish == "stop");
            else extract_tool_calls(result, &req.string_params, &req.no_py_bool_params);
            result.text = trim(result.text);
        }
    }
}

inline void finish_cancelled(tqllm::Model * model, const ChatRequest & req, DecodeResult & result, bool abort_engine) {
    if (abort_engine && model) {
        try { model->spec_abort(0); }
        catch (const std::exception & e) { std::fprintf(stderr, "tqserve: spec_abort after cancel failed: %s\n", e.what()); }
        catch (...) { std::fprintf(stderr, "tqserve: spec_abort after cancel failed\n"); }
    }
    if (req.observation) req.observation->finish("cancelled");
    result.finish_reason = "cancelled";
}

inline void observe_spec_tokens(const std::shared_ptr<Monitor::Request> & obs, const tqllm::Model & model, int slot, size_t n) {
    if (!obs) return;
    uint64_t dr = 0, ac = 0; model.spec_live_stats(slot, dr, ac); obs->tokens(static_cast<uint32_t>(n), dr, ac);
}

inline DecodeResult decode(const tqllm::Tokenizer & tokenizer, tqllm::Model & model, const ChatRequest & req,
                            uint32_t context, bool & slot_started) {
    DecodeResult result;
    uint32_t count = 0;
    const bool incremental = model.has_drafter() || model.incremental();
    PreparedImages images; PromptImagesGuard images_guard{&model, &images};
    const auto prompt = prepare(tokenizer, req, context, result, count, incremental ? &images : nullptr, model.vocab_size(), &model);
    if (!result.error.empty()) return result;
    if (req.is_cancelled && req.is_cancelled()) { finish_cancelled(nullptr, req, result, false); return result; }
    if (req.observation) req.observation->prefill(result.prompt_tokens);
    slot_started = images.spans.empty();
    // verify path (quantized qwen35 GGUF): chunked prefill, then DFlash2 drafts or one verified token per step.
    // The forward() loop below prefills token by token (one full weight pass per prompt token).
    if (incremental) {
        MongrelKvSingleSlotGuard<tqllm::Model> mk_guard{model, false};
        bool salt_matches = false;
        if (!mongrelkv_prepare_single_slot(model, req, mk_guard, salt_matches, result.error)) return result;
        model.set_sampling(req.temperature, req.top_p, req.top_k, req.seed, req.presence_penalty);
        if (!req.lora.empty()) model.set_lora(req.lora);
        model.set_penalties(req.repeat_penalty, req.frequency_penalty);
        model.set_ignore_eos(req.ignore_eos);
        model.set_continuation(req.continuation);
        begin_readouts(model, req);
        try {
            tqllm::PrefillObservation progress(observe_prefill(req.observation));
            tqllm::PrefillCancellation cancel(req.is_cancelled);
            result.cached_tokens = !salt_matches
                ? 0u
                : std::min<uint32_t>(model.prefix_reuse(0, prompt, images.spans), result.prompt_tokens);
            attach_and_release_prompt_images(model, images);
            slot_started = true;
            model.spec_begin(prompt, count, draft_length(model.native_mtp(), model.adaptive_depth()));
            result.cached_tokens = std::min<uint32_t>(model.prompt_reused(result.cached_tokens), result.prompt_tokens);
        } catch (const tqllm::PrefillCancelled &) {
            finish_cancelled(&model, req, result, true);
            return result;
        }
        if (req.is_cancelled && req.is_cancelled()) { finish_cancelled(&model, req, result, true); return result; }
        read_readouts(model, req, result);
        if (req.observation) req.observation->decoding();
        if (req.top_logprobs >= 0) {
            const auto & first = model.spec_tokens(0);
            const uint32_t chosen = !first.empty() ? first[0] : (tokenizer.eos_id() != ~0u ? tokenizer.eos_id() : 0u);
            read_first_logprobs(tokenizer, model, req, chosen, result);
        }
        RepeatGuard guard;
        AnswerEnd end{answer_end_id(tokenizer, req)};
        bool cancelled_mid = false;
        ThinkingBudgetGuard budget_guard(req, serve_options().muse_channels);
        if (!check_thinking_budget(budget_guard, tokenizer, req, serve_options(), model.spec_tokens(0))) {
            while (model.spec_advance()) {
                const auto & ids = model.spec_tokens(0);  // used before the next advance only
                observe_spec_tokens(req.observation, model, 0, ids.size());
                if (guard.check(ids) || end.reached(tokenizer, ids) ||
                    check_thinking_budget(budget_guard, tokenizer, req, serve_options(), ids)) break;
                if (req.is_cancelled && req.is_cancelled()) { model.spec_stop(); cancelled_mid = true; break; }
            }
        }
        uint64_t st[5] = {};
        finish(tokenizer, req, model.spec_finish(st), result, budget_guard.tripped ? budget_guard.cut_at : 0u);
        if (cancelled_mid) { if (req.observation) req.observation->finish("cancelled"); result.finish_reason = "cancelled"; }
        set_timings(result, st);
        return result;
    }
    if (req.mongrel_kv.has_value()) {
        result.error = "mongrel_kv_unsupported_architecture: MongrelKV requires an incremental engine path";
        return result;
    }
    if (req.top_logprobs >= 0) throw std::runtime_error("logprobs need the verify path (a quantized GGUF model)");
    if (!req.readouts.empty()) throw std::runtime_error("readouts need the verify path (a quantized GGUF model)");
    const auto t0 = std::chrono::steady_clock::now();
    // engines with a chunked prompt path take all but the last token at once; the rest step token by token
    uint32_t next = 0;
    try {
        tqllm::PrefillCancellation cancel(req.is_cancelled);
        tqllm::throw_if_prefill_cancelled();
        if (prompt.size() < 2 || !model.prefill_state(std::vector<uint32_t>(prompt.begin(), prompt.end() - 1), 0))
            for (uint32_t i = 0; i + 1 < prompt.size(); ++i) {
                tqllm::throw_if_prefill_cancelled();
                model.forward(prompt[i], i, false);
            }
        tqllm::throw_if_prefill_cancelled();
        next = model.forward(prompt.back(), static_cast<uint32_t>(prompt.size() - 1), true);
    } catch (const tqllm::PrefillCancelled &) {
        finish_cancelled(nullptr, req, result, false);
        return result;
    }
    if (req.is_cancelled && req.is_cancelled()) { finish_cancelled(nullptr, req, result, false); return result; }
    const auto t1 = std::chrono::steady_clock::now();
    if (req.observation) req.observation->decoding();
    result.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    struct DecodeClock {  // decode time ends when the loop exits, whichever way
        DecodeResult & r;
        std::chrono::steady_clock::time_point t;
        ~DecodeClock() { r.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }
    } clock{result, t1};
    std::vector<uint32_t> output;
    output.reserve(count);
    RepeatGuard guard;
    ThinkingBudgetGuard budget_guard(req, serve_options().muse_channels);
    const int64_t end = answer_end_id(tokenizer, req);
    for (uint32_t i = 0; i < count; ++i) {
        ++result.completion_tokens;
        if (req.continuation != 0) result.raw_token_ids.push_back(next);
        if ((tokenizer.is_eog(next) && !req.ignore_eos) || (int64_t(next) == end && !opens_thinking(tokenizer, output))) {
            result.finish_reason = "stop";
            break;
        }
        if (!tokenizer.is_eog(next)) output.push_back(next);
        if (req.observation) req.observation->tokens(static_cast<uint32_t>(output.size()));
        if (guard.check(output) || check_thinking_budget(budget_guard, tokenizer, req, serve_options(), result.raw_token_ids)) break;
        result.text = tokenizer.decode(output);
        if (!req.stop.empty()) {
            const bool th = req.thinking || (req.continuation != 2 && opens_thinking(tokenizer, output));
            auto from = output.begin();
            if (th) { const auto te = tokenizer.encode(serve_options().think_close); const auto at = te.size() == 1 ? std::find(output.begin(), output.end(), te[0]) : output.end(); from = at == output.end() ? output.end() : (at + 1); }
            const std::string ans = from == output.begin() ? result.text : tokenizer.decode({from, output.end()});
            if (const size_t at = mistral_find_earliest_stop(ans, req.stop); at != std::string::npos) {
                if (from == output.begin()) result.text.resize(at);
                result.finish_reason = "stop";
                result.at_stop_text = true;
                break;
            }
        }
        if (req.is_cancelled && req.is_cancelled()) { finish_cancelled(nullptr, req, result, false); return result; }
        if (i + 1 < count) next = model.forward(next, static_cast<uint32_t>(prompt.size()) + i, true);
    }
    if (req.return_token_ids) result.token_ids = output;
    const std::string pre_stop_finish = result.finish_reason;
    const bool ended = pre_stop_finish == "stop" && !result.at_stop_text;  // by the model
    split_reasoning(tokenizer, req, output, result);
    const bool in_stream_budget = serve_options().muse_channels && req.thinking_budget > 0 &&
                                  static_cast<uint32_t>(req.thinking_budget) < req.max_tokens;
    const bool defer_tool = (req.continuation == 1 && pre_stop_finish == "length" &&
                             (!in_stream_budget || budget_guard.tripped));
    if (req.tools && (serve_options().mistral_tools || !defer_tool)) {
        if (serve_options().mistral_tools)
            (void)apply_mistral_tool_calls(tokenizer, output, serve_options().think_close, req.stop, pre_stop_finish, defer_tool, result, ended);
        else extract_tool_calls(result, &req.string_params, &req.no_py_bool_params);
        result.text = trim(result.text);
    }
    return result;
}

// [<tool_call>]\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>...</function>\n</tool_call>: values that parse as
// JSON (numbers, booleans, objects, arrays) are kept as JSON, anything else becomes a string.
// The tokenizer normally drops the special DSML marker (token 128825), leaving
// `< calls>`, `< invoke name="...">`, `< parameter name="..." string="...">`, `</ parameter>`, `</ invoke>`, `</ calls>`.
inline bool dsml_attr(std::string_view tag, std::string_view attr, std::string & out) {
    const std::string key = std::string(attr) + "=\"";
    size_t p = tag.find(key);
    while (p != std::string_view::npos && p > 0 && tag[p - 1] != ' ' && tag[p - 1] != '\t' && tag[p - 1] != '\n')
        p = tag.find(key, p + 1);
    if (p == std::string_view::npos) return false;
    p += key.size();
    const size_t q = tag.find('"', p);
    if (q == std::string_view::npos) return false;
    out = std::string(tag.substr(p, q - p));
    return true;
}

inline size_t dsml_find_any(std::string_view text, size_t from, std::string_view a, std::string_view b, size_t & matched_len) {
    const size_t pa = text.find(a, from), pb = text.find(b, from);
    if (pa == std::string_view::npos && pb == std::string_view::npos) { matched_len = 0; return std::string_view::npos; }
    if (pa <= pb) { matched_len = a.size(); return pa; }
    matched_len = b.size();
    return pb;
}

inline size_t dsml_tag_size(std::string_view text, size_t at, std::string_view a, std::string_view b) {
    if (text.compare(at, a.size(), a) == 0) return a.size();
    if (text.compare(at, b.size(), b) == 0) return b.size();
    return 0;
}

inline void extract_dsml_tool_calls(DecodeResult & r, ToolOpener opener) {
    static constexpr std::string_view kCallsClose0 = "</ calls>";
    static constexpr std::string_view kCallsClose1 = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>";
    static constexpr std::string_view kInvClose0 = "</ invoke>";
    static constexpr std::string_view kInvClose1 = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C invoke>";
    static constexpr std::string_view kParOpen0 = "< parameter ";
    static constexpr std::string_view kParOpen1 = "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter ";
    static constexpr std::string_view kParClose0 = "</ parameter>";
    static constexpr std::string_view kParClose1 = "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C parameter>";

    const std::string text = r.text;
    const std::string_view env(text);
    const bool cut = r.finish_reason == "length", ended = !cut && !r.at_stop_text;
    size_t at = opener.invocation, call_at = at;
    bool open = true;  // until the closing </ calls>, or the end of a reply that the model ended
    bool closed = false;
    while ((at = env.find_first_not_of(" \t\r\n", at)) != std::string_view::npos) {
        if (dsml_tag_size(env, at, kCallsClose0, kCallsClose1)) {
            open = false, closed = true;
            break;
        }
        call_at = at;
        const size_t inv_len = dsml_tag_size(env, at, kDsmlInvoke0, kDsmlInvoke1);
        if (!inv_len) break;
        at += inv_len;
        const size_t tag_end = env.find_first_of("<>", at);
        ToolCall call;
        if (tag_end == std::string_view::npos || env[tag_end] != '>' ||
            !dsml_attr(env.substr(at, tag_end - at), "name", call.name) || call.name.empty()) break;
        at = tag_end + 1;
        std::string args = "{";
        size_t inv_close = 0;
        while ((at = env.find_first_not_of(" \t\r\n", at)) != std::string_view::npos) {
            inv_close = dsml_tag_size(env, at, kInvClose0, kInvClose1);
            if (inv_close) break;
            const size_t par_len = dsml_tag_size(env, at, kParOpen0, kParOpen1);
            if (!par_len) break;
            at += par_len;
            const size_t pe = env.find_first_of("<>", at);
            if (pe == std::string_view::npos || env[pe] != '>') break;
            const std::string_view phdr = env.substr(at, pe - at);
            std::string key;
            size_t pclen = 0;
            const size_t ve = dsml_find_any(env, pe + 1, kParClose0, kParClose1, pclen);
            if (ve == std::string_view::npos || !dsml_attr(phdr, "name", key)) break;
            const std::string value(env.substr(pe + 1, ve - (pe + 1)));
            at = ve + pclen;
            std::string is_str;
            const bool force_string = dsml_attr(phdr, "string", is_str) && is_str == "true";
            if (args.size() > 1) args += ", ";
            jstr(args, key);
            args += ": ";
            if (!force_string && valid_json_text(value)) args += value;
            else jstr(args, value);
        }
        // Every parameter is closed and the model ended the reply: only the closing tag is missing.
        if (!inv_close && (!ended || at != std::string_view::npos)) break;
        call.arguments = args + "}";
        r.tool_calls.push_back(std::move(call));
        if (inv_close) at += inv_close;
        if (at == std::string_view::npos || env.find_first_not_of(" \t\r\n", at) == std::string_view::npos) {
            open = false;  // the last call is complete
            break;
        }
    }
    if (cut && !closed) r.tool_calls.clear(), open = true;  // the token limit cut the block: all of its calls or none
    end_tool_calls(r, opener.at, open ? text.substr(call_at) : std::string(), open);
}

// The </function> that ends the call at `at` (npos: none), and whether its last parameter has no end. A </function> inside
// a parameter's value is text: the parameter's own closing tag comes behind it, before the next call.
inline std::pair<size_t, bool> qwen_call_end(const std::string & t, size_t at) {
    static constexpr std::string_view kEnd = "</function>", kPar = "<parameter=", kParEnd = "</parameter>";
    for (size_t p = at, end = t.find(kEnd, at);;) {
        p = t.find(kPar, p);
        if (p == std::string::npos || p > end) return {end, false};
        const size_t close = t.find(kParEnd, p);
        if (close == std::string::npos) return {end, true};
        if (close > end) {
            const size_t next = t.find("<function=", end);
            if (next < close) return {end, true};
            end = t.find(kEnd, close);
        }
        p = close + kParEnd.size();
    }
}

inline void extract_tool_calls(DecodeResult & r, const std::map<std::string, std::set<std::string>> * string_params,
                               const std::map<std::string, std::set<std::string>> * no_py_bool_params) {
    if (serve_options().keep_high) { extract_inkling_tool_calls(r); return; }
    if (extract_atem_tool_calls_impl<DecodeResult, ToolCall>(r, string_params, [](std::string & o, const std::string & s) { jstr(o, s); }, no_py_bool_params)) return;
    const auto opener = ToolOpenerScan{}.scan(r.text);
    if (opener.invocation != std::string_view::npos) { extract_dsml_tool_calls(r, opener); return; }
    // <tool_call> / </tool_call> are special tokens the detokenizer drops, so blocks are found by <function=...>.
    const auto first_fn = r.text.find("<function=");
    if (first_fn == std::string::npos) {
        if (const size_t o = orphan_tool_tail(r.text); o < r.text.size()) r.text = trim(r.text.substr(0, o));
        return;
    }
    size_t at = first_fn;
    const bool cut = r.finish_reason == "length" || r.at_stop_text;
    std::string left;
    bool open = false;
    while ((at = r.text.find("<function=", at)) != std::string::npos) {
        const auto [end, unclosed] = qwen_call_end(r.text, at);
        // half a call: a parameter that nothing ends, or cut by the token limit or the client's stop text
        // (then the last </function> may be text as well)
        const bool last = end == std::string::npos || r.text.find("<function=", end) == std::string::npos;
        if ((cut && last && (unclosed || end == std::string::npos)) || (unclosed && end == std::string::npos)) {
            left += r.text.substr(at);
            open = true;
            break;
        }
        const std::string block = r.text.substr(at, end == std::string::npos ? std::string::npos : end - at);
        at = end == std::string::npos ? r.text.size() : end + 11;
        const auto fe = block.find('>');
        ToolCall call;
        if (fe != std::string::npos) call.name = trim(block.substr(10, fe - 10));
        if (call.name.empty()) {
            left += block + (end == std::string::npos ? "" : "</function>");
            continue;
        }
        std::string args = "{";
        size_t p = fe;
        while ((p = block.find("<parameter=", p)) != std::string::npos) {
            const auto pe = block.find('>', p);
            if (pe == std::string::npos) break;
            const std::string key = trim(block.substr(p + 11, pe - p - 11));
            const auto ve = block.find("</parameter>", pe);
            std::string value = block.substr(pe + 1, ve == std::string::npos ? std::string::npos : ve - pe - 1);
            if (!value.empty() && value.front() == '\n') value.erase(0, 1);
            if (!value.empty() && value.back() == '\n') value.pop_back();
            if (args.size() > 1) args += ", ";
            jstr(args, key);
            args += ": ";
            append_xml_tool_param_value(args, call.name, key, value, string_params,
                                        [](std::string & o, const std::string & s) { jstr(o, s); }, no_py_bool_params);
            p = ve == std::string::npos ? block.size() : ve;
        }
        call.arguments = args + "}";
        r.tool_calls.push_back(std::move(call));
    }
    end_tool_calls(r, opener.at, left, open);
}

inline void usage_timings(std::string & out, const DecodeResult & result);

inline void choice_json(std::string & out, const DecodeResult & result, bool chat, size_t index) {
    out += "{\"index\":" + std::to_string(index) + ",";
    if (chat) {
        out += "\"message\":{\"role\":\"assistant\",\"content\":";
        if (result.tool_calls.empty() || !result.text.empty()) jstr(out, result.text);
        else out += "null";
        if (!result.reasoning.empty()) {
            out += ",\"reasoning_content\":";
            jstr(out, result.reasoning);
        }
        if (!result.tool_calls.empty()) {
            out += ",\"tool_calls\":[";
            for (size_t i = 0; i < result.tool_calls.size(); ++i) {
                if (i) out.push_back(',');
                out += "{\"id\":";
                jstr(out, "call_" + std::to_string(i));
                out += ",\"type\":\"function\",\"function\":{\"name\":";
                jstr(out, result.tool_calls[i].name);
                out += ",\"arguments\":";
                jstr(out, result.tool_calls[i].arguments);
                out += "}}";
            }
            out.push_back(']');
        }
        out += "},";
    } else {
        out += "\"text\":";
        jstr(out, result.text);
        out += ',';
    }
    if (!result.token_ids.empty()) {
        out += "\"token_ids\":[";
        for (size_t i = 0; i < result.token_ids.size(); ++i) out += (i ? "," : "") + std::to_string(result.token_ids[i]);
        out += "],";
    }
    if (result.first.ok) logprobs_json(out, result.first, chat);
    if (!result.readouts.empty()) readouts_json(out, result.readouts, result.readout_lp);
    out += "\"finish_reason\":";
    jstr(out, result.finish_reason);
    out += "}";
}

// one choice per result (a list of prompts: choices[k] answers prompt k); usage and timings summed over them
inline std::string completion_json(const std::string & model, const std::vector<DecodeResult> & results, bool chat) {
    std::string out = "{\"id\":";
    jstr(out, chat ? "chatcmpl-tqllm" : "cmpl-tqllm");
    out += chat ? ",\"object\":\"chat.completion\",\"model\":" : ",\"object\":\"text_completion\",\"model\":";
    jstr(out, model);
    out += ",\"choices\":[";
    DecodeResult sum;
    bool all_q = !results.empty(), all_l = !results.empty();
    double q_sum = 0.0, l_sum = 0.0;
    for (size_t k = 0; k < results.size(); ++k) {
        if (k) out.push_back(',');
        choice_json(out, results[k], chat, k);
        sum.prompt_tokens += results[k].prompt_tokens;
        sum.cached_tokens += results[k].cached_tokens;
        sum.completion_tokens += results[k].completion_tokens;
        sum.prefill_ms += results[k].prefill_ms;
        sum.decode_ms += results[k].decode_ms;
        sum.draft_n += results[k].draft_n;
        sum.draft_accepted += results[k].draft_accepted;
        if (std::isfinite(results[k].queue_ms) && results[k].queue_ms >= 0.0) q_sum += results[k].queue_ms; else all_q = false;
        if (std::isfinite(results[k].load_ms) && results[k].load_ms >= 0.0) l_sum += results[k].load_ms; else all_l = false;
    }
    if (all_q) sum.queue_ms = q_sum;
    if (all_l) sum.load_ms = l_sum;
    out += "]";
    usage_timings(out, results.size() == 1 ? results[0] : sum);
    out += "}";
    return out;
}
inline std::string completion_json(const std::string & model, const DecodeResult & result, bool chat) {
    return completion_json(model, std::vector<DecodeResult>{result}, chat);
}

// ,"usage":{...},"timings":{...} (llama.cpp-style engine timings)
inline void usage_timings(std::string & out, const DecodeResult & result) {
    out += ",\"usage\":{\"prompt_tokens\":" + std::to_string(result.prompt_tokens);
    out += ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(result.cached_tokens) + "}";
    out += ",\"completion_tokens\":" + std::to_string(result.completion_tokens);
    out += ",\"total_tokens\":" + std::to_string(result.prompt_tokens + result.completion_tokens) + "}";
    // llama.cpp-style engine timings; the first token comes from prefill, so decode rate = (n - 1) / decode time
    const uint32_t n = result.completion_tokens;
    auto num = [](double v) { char b[32]; std::snprintf(b, sizeof b, "%.3f", v); return std::string(b); };
    out += ",\"timings\":{\"prompt_n\":" + std::to_string(result.prompt_tokens) + ",\"prompt_ms\":" + num(result.prefill_ms);
    out += ",\"prompt_per_second\":" + num(result.prefill_ms > 0 ? result.prompt_tokens * 1000.0 / result.prefill_ms : 0);
    out += ",\"predicted_n\":" + std::to_string(n) + ",\"predicted_ms\":" + num(result.decode_ms);
    out += ",\"predicted_per_second\":" + num(result.decode_ms > 0 && n > 1 ? (n - 1) * 1000.0 / result.decode_ms : 0);
    if (std::isfinite(result.queue_ms) && result.queue_ms >= 0.0)
        out += ",\"queue_ms\":" + (result.queue_ms == 0.0 ? std::string("0") : num(result.queue_ms));
    if (std::isfinite(result.load_ms) && result.load_ms >= 0.0)
        out += ",\"load_ms\":" + (result.load_ms == 0.0 ? std::string("0") : num(result.load_ms));
    out += ",\"draft_n\":" + std::to_string(result.draft_n) + ",\"draft_n_accepted\":" + std::to_string(result.draft_accepted) + "}";
    // TQLLM_DEBUG=reqlog: one line per finished request with the same tok/s the client gets (llama.cpp-style:
    // decode rate excludes the first token, which the prefill produced).
    if (tqllm::debug_on("reqlog")) {
        const double pre_tps = result.prefill_ms > 0 ? result.prompt_tokens * 1000.0 / result.prefill_ms : 0;
        const double dec_tps = result.decode_ms > 0 && n > 1 ? (n - 1) * 1000.0 / result.decode_ms : 0;
        std::fprintf(stderr, "reqlog: prompt %u tokens %.1f ms (%.1f tok/s) | decode %u tokens %.1f ms (%.1f tok/s) | draft %llu/%llu (%.0f%%)\n",
                     result.prompt_tokens, result.prefill_ms, pre_tps, n, result.decode_ms, dec_tps,
                     (unsigned long long) result.draft_accepted, (unsigned long long) result.draft_n,
                     result.draft_n ? 100.0 * result.draft_accepted / result.draft_n : 0.0);
    }
}

// SSE output of one request. update() sends what the ids generated so far add to the reasoning / content texts that
// finish() would return; text that can still change (a partial UTF-8 sequence, a possible stop-string prefix) is held
// back. With tools, content goes out at the end with the parsed tool calls. close() ends with usage + timings, [DONE].
class StreamWriter {
public:
    using Send = std::function<bool(const std::string &)>;  // false: the client went away
    StreamWriter(const tqllm::Tokenizer & tok, const ChatRequest & req, std::string model, Send send)
        : tok_(tok), req_(req), plain_(req), model_(std::move(model)), send_(std::move(send)),
          created_(std::to_string(std::time(nullptr))) {
        plain_.tools = false;
        plain_.return_token_ids = true;  // the reference detects thinking after finish() filters ignored EOS tokens
        for (const auto & st : req.stop) hold_ = std::max(hold_, st.empty() ? size_t(0) : st.size() - 1);
        end_id_ = answer_end_id(tok_, req);
        thinking_ = req.thinking;
        muse_channels_ = serve_options().muse_channels;
        if (muse_channels_) {
            mc_start_id_ = tok_.special_id("<|start|>");
            mc_msg_id_ = tok_.special_id("<|message|>");
            mc_eom_id_ = tok_.special_id("<|eom|>");
            mc_in_header_ = muse_prompt_left_header_open(tok_, req_);
            mc_is_reasoning_ = false;
        } else {
            if (!serve_options().think_close.empty()) {
                const auto te = tok_.encode(serve_options().think_close);  // finish() splits on this id only when it is one token
                think_id_ = te.size() == 1 ? int64_t(te[0]) : -1;
            }
            if (!serve_options().think_open.empty())
                if (const auto to = tok_.encode(serve_options().think_open); to.size() == 1) open_id_ = int64_t(to[0]);
            if (req.tools && serve_options().mistral_tools && tok_.special_id("[ARGS]") != ~0u)
                if (const uint32_t tcid = tok_.special_id("[TOOL_CALLS]"); tcid != ~0u) tool_calls_id_ = int64_t(tcid);
        }
    }
    // Feed `n` new raw tokens incrementally (O(n) total across Phase 1, forced-close tokens, and Phase 2).
    bool append(const uint32_t * ids, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            take(ids[i]);
            if (thinking_ && !emit_view(view(rraw_, rlead_, rlast_), sr_, true)) return false;
            const std::string_view text = answer_view();
            if (text.size() == answer_size_) continue;
            answer_size_ = text.size();
            const std::string_view out = req_.tools ? text.substr(0, tool_delta_limit(text, tool_scan_, text.empty() ? 0 : alast_ - alead_)) : text;
            if (!emit_view(out, sc_, false)) return false;
        }
        return true;
    }
    bool update(const std::vector<uint32_t> & gen) {  // O(n) incremental; matches update_reference()
        const size_t from = std::min(seen_, gen.size());
        if (!append(gen.data() + from, gen.size() - from)) return false;
        seen_ = std::max(seen_, gen.size());
        return true;
    }
    // the original whole-prefix algorithm (O(n) per token): the test oracle for update()
    bool update_reference(const std::vector<uint32_t> & gen) {
        for (size_t k = std::min(seen_ + 1, gen.size()); k <= gen.size() && k > seen_; ++k) {
            DecodeResult r;
            std::vector<uint32_t> prefix(gen.begin(), gen.begin() + std::ptrdiff_t(k));
            if (req_.tools && tool_calls_id_ >= 0) {
                std::vector<uint32_t> vis; vis.reserve(prefix.size());
                for (uint32_t id : prefix) { if (!tok_.is_eog(id)) vis.push_back(id); else if (!plain_.ignore_eos) break; }
                strip_mistral_tool_prefix(vis, tool_calls_id_, think_id_, plain_.thinking || (plain_.continuation != 2 && opens_thinking(tok_, vis)));
                prefix = std::move(vis);
            }
            finish(tok_, plain_, prefix, r);
            if (!thinking_ && open_id_ >= 0) thinking_ = (plain_.continuation != 2 && opens_thinking(tok_, r.token_ids));
            if (!emit(r.reasoning, sr_, true, false)) return false;
            if (req_.tools) { if (!emit_tool_text(r.text, sc_)) return false; }
            else if (!emit(r.text, sc_, false, false)) return false;
        }
        seen_ = std::max(seen_, gen.size());
        return true;
    }
    bool close(const DecodeResult & result) {
        if (!emit(result.reasoning, sr_, true, true) || !emit(result.text, sc_, false, true)) return false;
        std::string out = head() + "\"choices\":[{\"index\":0,";
        if (req_.chat) {
            out += "\"delta\":{";
            if (!result.tool_calls.empty()) {
                out += "\"tool_calls\":[";
                for (size_t i = 0; i < result.tool_calls.size(); ++i) {
                    if (i) out.push_back(',');
                    out += "{\"index\":" + std::to_string(i) + ",\"id\":";
                    jstr(out, "call_" + std::to_string(i));
                    out += ",\"type\":\"function\",\"function\":{\"name\":";
                    jstr(out, result.tool_calls[i].name);
                    out += ",\"arguments\":";
                    jstr(out, result.tool_calls[i].arguments);
                    out += "}}";
                }
                out.push_back(']');
            }
            out += "},";
        } else {
            out += "\"text\":\"\",";
        }
        out += "\"finish_reason\":";
        jstr(out, result.finish_reason);
        out += "}]";
        usage_timings(out, result);
        out += "}";
        return send_("data: " + out + "\n\n") && send_("data: [DONE]\n\n");
    }
    bool error(const std::string & message) { return send_("data: " + json_error(message) + "\n\n"); }
    // thinking budget: send what is left of a phase's deltas without the final chunk; a phase-2 writer skips the role
    bool flush(const DecodeResult & r) {
        return emit(r.reasoning, sr_, true, true) && emit(r.text, sc_, false, true);
    }
    void mark_role_sent() { role_sent_ = true; }

private:
    std::string head() const {
        std::string out = "{\"id\":";
        jstr(out, req_.chat ? "chatcmpl-tqllm" : "cmpl-tqllm");
        out += req_.chat ? ",\"object\":\"chat.completion.chunk\"" : ",\"object\":\"text_completion\"";
        out += ",\"created\":" + created_ + ",\"model\":";
        jstr(out, model_);
        out += ',';
        return out;
    }
    // bytes at the end of `t` that may still change: an incomplete UTF-8 sequence or a replacement character
    static size_t unstable_tail(const std::string & t) {
        if (t.size() >= 3 && t.compare(t.size() - 3, 3, "\xEF\xBF\xBD") == 0) return 3;
        for (size_t k = 1; k <= 3 && k <= t.size(); ++k) {
            const auto c = static_cast<unsigned char>(t[t.size() - k]);
            if ((c & 0xC0) == 0x80) continue;                          // continuation byte
            const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
            return need > k ? k : 0;
        }
        return 0;
    }
    bool emit_tool_text(const std::string & raw, std::string & sent) {
        const size_t lead = raw.find_first_not_of(" \t\r\n");
        if (lead == std::string::npos) return true;
        const std::string t = raw.substr(lead);
        ToolOpenerScan scan;
        const size_t end = tool_delta_limit(t, scan, t.size());
        return end <= sent.size() ? true : emit(t.substr(0, end), sent, false, false);
    }
    // finish() trims thinking answers and prose before tool calls
    static size_t rstrip(std::string_view t, size_t end) { while (end > 0 && ws(t[end - 1])) --end; return end; }
    static bool ws(char c) {return c == ' ' || c == '\t' || c == '\r' || c == '\n';}
    static std::string_view view(const std::string & raw, size_t lead, size_t last) {
        return lead == std::string::npos || last <= lead ? std::string_view() : std::string_view(raw).substr(lead, last - lead);
    }
    // trim() bounds kept as bytes arrive: first non-whitespace byte and one past the last
    static void extend_trim(const std::string & raw, size_t from, size_t & lead, size_t & last) {
        for (size_t i = from; i < raw.size(); ++i)
            if (!ws(raw[i])) {if (lead == std::string::npos) lead = i; last = i + 1;}
    }
    void take(uint32_t t) {  // the same token handling as finish(): stop at EOS, split reasoning at </think>
        if (done_) return;
        if (tok_.is_eog(t)) {if (!req_.ignore_eos) done_ = true; return;}  // ignore_eos: counted, not printed
        if (muse_channels_) {
            ++taken_;
            if ((mc_start_id_ != ~0u && t == mc_start_id_) || (mc_eom_id_ != ~0u && t == mc_eom_id_)) {
                if (mc_is_reasoning_) {
                    if (rlead_ == std::string::npos) {
                        rraw_.clear();
                        rlast_ = 0;
                    } else {
                        if (rlead_ > 0) {
                            rraw_.erase(0, rlead_);
                            rlast_ -= rlead_;
                            rlead_ = 0;
                        }
                        rraw_.resize(rlast_);
                    }
                    mc_r_seg_started_ = false;
                    mc_r_pending_nl_ = false;
                }
                mc_in_header_ = true;
                mc_header_.clear();
                mc_is_reasoning_ = false;
                return;
            }
            if (mc_msg_id_ != ~0u && t == mc_msg_id_) {
                mc_in_header_ = false;
                mc_is_reasoning_ = (mc_header_.find("to=self") != std::string::npos ||
                                    mc_header_.find("to=commentary") != std::string::npos);
                if (mc_is_reasoning_) {
                    thinking_ = true;
                    mc_r_seg_started_ = false;
                    mc_r_pending_nl_ = !rraw_.empty();
                }
                return;
            }
            if (mc_in_header_) {
                mc_header_ += tok_.decode({t});
                return;
            }
            const std::string piece = tok_.decode({t});
            if (mc_is_reasoning_) {
                if (!mc_r_seg_started_) {
                    size_t a = 0;
                    while (a < piece.size() && ws(piece[a])) ++a;
                    if (a == piece.size()) return;
                    mc_r_seg_started_ = true;
                    if (mc_r_pending_nl_) {
                        rraw_.push_back('\n');
                        mc_r_pending_nl_ = false;
                    }
                    const size_t from = rraw_.size();
                    rraw_.append(piece, a, std::string::npos);
                    extend_trim(rraw_, from, rlead_, rlast_);
                } else {
                    const size_t from = rraw_.size();
                    rraw_ += piece;
                    extend_trim(rraw_, from, rlead_, rlast_);
                }
            } else {
                const size_t from = araw_.size();
                araw_ += piece;
                extend_trim(araw_, from, alead_, alast_);
            }
            return;
        }
        // the reply opens a thinking message (opens_thinking(): within its first 3 tokens, nothing printed before it)
        if (!thinking_ && req_.continuation != 2 && taken_ < 3 && open_id_ >= 0 && int64_t(t) == open_id_ && araw_.empty()) thinking_ = true;
        if (!thinking_ && int64_t(t) == end_id_) {done_ = true; return;}  // answer_open: the answer message ended
        ++taken_;
        if (thinking_ && !in_answer_ && think_id_ >= 0 && int64_t(t) == think_id_) {in_answer_ = true; return;}
        if ((!thinking_ || in_answer_) && tool_calls_id_ >= 0 && int64_t(t) == tool_calls_id_) {in_tool_calls_ = true; return;}
        if (in_tool_calls_) return;
        std::string & raw = thinking_ && !in_answer_ ? rraw_ : araw_;
        const size_t from = raw.size();
        raw += tok_.decode({t});
        if (&raw == &rraw_) extend_trim(rraw_, from, rlead_, rlast_);
        else if (thinking_ || req_.tools) extend_trim(araw_, from, alead_, alast_);
    }
    // Keep stop offsets in the raw answer, including whitespace that may be part of a stop.
    std::string_view answer_view() {
        const std::string_view raw(araw_);
        if (stop_at_ == std::string::npos) {
            const size_t from = stop_scan_ > hold_ ? stop_scan_ - hold_ : 0;
            for (const auto & st : req_.stop)
                if (!st.empty()) stop_at_ = std::min(stop_at_, raw.find(st, from));
            stop_scan_ = raw.size();
            if (stop_at_ != std::string::npos) {
                done_ = true;
                if (thinking_ || muse_channels_) alast_ = rstrip(raw, std::min(alast_, stop_at_));
            }
        }
        const size_t end = std::min(raw.size(), stop_at_);
        if (thinking_ || muse_channels_) return view(araw_, alead_, alast_);
        if (req_.tools) return view(araw_, alead_, end);
        return raw.substr(0, end);
    }
    size_t tool_delta_limit(std::string_view t, ToolOpenerScan &scan, size_t last) const {
        // Neither the possible stop suffix nor whitespace that would be trimmed may disambiguate a tool marker.
        // The incremental caller already knows where trailing whitespace begins in the full answer.
        const size_t stable = char_boundary(t, t.size() - std::min(t.size(), hold_));
        const size_t trimmed = rstrip(t, std::min(stable, last));
        return rstrip(t, tool_stream_limit(t.substr(0, trimmed), scan));
    }
    static size_t unstable_tail_view(std::string_view t) {
        if (t.size() >= 3 && t.compare(t.size() - 3, 3, "\xEF\xBF\xBD") == 0) return 3;
        for (size_t k = 1; k <= 3 && k <= t.size(); ++k) {
            const auto c = static_cast<unsigned char>(t[t.size() - k]);
            if ((c & 0xC0) == 0x80) continue;
            const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
            return need > k ? k : 0;
        }
        return 0;
    }
    // emit() for a growing view: what was sent is a prefix by construction, so no prefix compare
    // a cut inside a multi-byte character (the stop-string hold is a byte count) moves back to its first byte: a piece
    // never ends mid-character, so the JSON sanitiser (json_out.hpp) never sees half of a valid character
    static size_t char_boundary(std::string_view t, size_t end) {
        while (end > 0 && end < t.size() && (static_cast<unsigned char>(t[end]) & 0xC0) == 0x80) --end;
        return end;
    }
    size_t answer_delta_end(std::string_view full, size_t end) const {
        const size_t stable = req_.tools ? end : end - std::min(end, hold_);
        return req_.tools || thinking_ || muse_channels_ ? rstrip(full, stable) : stable;
    }
    bool emit_view(std::string_view full, std::string & sent, bool reasoning) {
        if (full.size() <= sent.size()) return true;
        size_t end = full.size() - std::min(full.size(), unstable_tail_view(full));
        if (!reasoning) end = answer_delta_end(full, end);
        end = char_boundary(full, end);
        if (end <= sent.size()) return true;
        return send_piece(std::string(full.substr(sent.size(), end - sent.size())), sent, reasoning);
    }
    bool emit(const std::string & full, std::string & sent, bool reasoning, bool final) {
        if (full.size() <= sent.size() || full.compare(0, sent.size(), sent) != 0) return true;  // nothing new / not a prefix
        size_t end = full.size();
        if (!final) {
            end -= std::min(end, unstable_tail(full));
            if (!reasoning) end = answer_delta_end(full, end);
            end = char_boundary(full, end);
        }
        if (end <= sent.size()) return true;
        return send_piece(full.substr(sent.size(), end - sent.size()), sent, reasoning);
    }
    bool send_piece(const std::string & piece, std::string & sent, bool reasoning) {
        sent += piece;
        std::string out = head() + "\"choices\":[{\"index\":0,";
        if (req_.chat) {
            out += "\"delta\":{";
            if (!role_sent_) out += "\"role\":\"assistant\",";
            role_sent_ = true;
            out += reasoning ? "\"reasoning_content\":" : "\"content\":";
            jstr(out, piece);
            out += "},";
        } else {
            out += "\"text\":";
            jstr(out, piece);
            out += ',';
        }
        out += "\"finish_reason\":null}]}";
        return send_("data: " + out + "\n\n");
    }
    const tqllm::Tokenizer & tok_;
    const ChatRequest & req_;
    ChatRequest plain_;  // req without tool parsing: intermediate texts
    std::string model_;
    Send send_;
    std::string created_, sr_, sc_;
    size_t hold_ = 0, seen_ = 0, answer_size_ = 0;
    bool role_sent_ = false;
    // incremental update() state
    int64_t think_id_ = -1, end_id_ = -1, tool_calls_id_ = -1;
    bool done_ = false, in_answer_ = false, thinking_ = false, in_tool_calls_ = false;  // thinking_: the request thinks, or the reply opened a thinking message
    bool muse_channels_ = false, mc_in_header_ = false, mc_is_reasoning_ = false;
    bool mc_r_seg_started_ = false, mc_r_pending_nl_ = false;
    uint32_t mc_start_id_ = ~0u, mc_msg_id_ = ~0u, mc_eom_id_ = ~0u;
    std::string mc_header_;
    int64_t open_id_ = -1;
    size_t taken_ = 0;
    std::string rraw_, araw_;
    size_t rlead_ = std::string::npos, rlast_ = 0, alead_ = std::string::npos, alast_ = 0;
    size_t stop_at_ = std::string::npos, stop_scan_ = 0;
    ToolOpenerScan tool_scan_;
};

// np = 1 streaming: begin / advance / finish on the model, `on_tokens` after every step (false: client gone, stop).
// Models without the verify path (no chunked prefill) get the whole answer from decode(), sent at the end.
inline DecodeResult decode_stream(const tqllm::Tokenizer & tokenizer, tqllm::Model & model, const ChatRequest & req,
                                  uint32_t context, const std::function<bool(const std::vector<uint32_t> &)> & on_tokens,
                                  bool & slot_started) {
    if (!model.has_drafter() && !model.incremental()) return decode(tokenizer, model, req, context, slot_started);
    DecodeResult result;
    uint32_t count = 0;
    PreparedImages images; PromptImagesGuard images_guard{&model, &images};
    const auto prompt = prepare(tokenizer, req, context, result, count, &images, model.vocab_size(), &model);
    if (!result.error.empty()) return result;
    if (req.is_cancelled && req.is_cancelled()) { finish_cancelled(nullptr, req, result, false); return result; }
    if (req.observation) req.observation->prefill(result.prompt_tokens);
    MongrelKvSingleSlotGuard<tqllm::Model> mk_guard{model, false};
    bool salt_matches = false;
    if (!mongrelkv_prepare_single_slot(model, req, mk_guard, salt_matches, result.error)) return result;
    slot_started = images.spans.empty();
    model.set_sampling(req.temperature, req.top_p, req.top_k, req.seed, req.presence_penalty);
    if (!req.lora.empty()) model.set_lora(req.lora);
    model.set_penalties(req.repeat_penalty, req.frequency_penalty);
    model.set_ignore_eos(req.ignore_eos);
    model.set_continuation(req.continuation);
    // the prefill chooses the first token before its remaining work (MTP catch-up, bank refill): engines with the hook
    // stream it from there, the others right after spec_begin, so the time to first token is the prefill's
    bool live = true, sent = false, aborted = false;
    auto send_first = [&] {
        if (sent) return; sent = true;
        if (const auto & first = model.spec_tokens(0); !first.empty()) {
            if (req.observation) req.observation->tokens(static_cast<uint32_t>(first.size()));
            if (!on_tokens(first)) { if (req.observation) req.observation->finish("cancelled"); live = false; aborted = true; }
        } else sent = false;
    };
    try {
        struct HookReset { tqllm::Model & m; ~HookReset() { m.set_first_token_hook(nullptr); } } hook_reset{model};
        model.set_first_token_hook(send_first);
        tqllm::PrefillObservation progress(observe_prefill(req.observation));
        tqllm::PrefillCancellation cancel(req.is_cancelled);
        result.cached_tokens = !salt_matches
            ? 0u
            : std::min<uint32_t>(model.prefix_reuse(0, prompt, images.spans), result.prompt_tokens);
        attach_and_release_prompt_images(model, images);
        slot_started = true;
        model.spec_begin(prompt, count, draft_length(model.native_mtp(), model.adaptive_depth()));
        result.cached_tokens = std::min<uint32_t>(model.prompt_reused(result.cached_tokens), result.prompt_tokens);
    } catch (const tqllm::PrefillCancelled &) {
        finish_cancelled(&model, req, result, true);
        return result;
    }
    if (req.is_cancelled && req.is_cancelled()) { finish_cancelled(&model, req, result, true); return result; }
    if (req.observation) req.observation->decoding();
    RepeatGuard guard;
    AnswerEnd end{answer_end_id(tokenizer, req)};
    ThinkingBudgetGuard budget_guard(req, serve_options().muse_channels);
    send_first();
    if (live && !check_thinking_budget(budget_guard, tokenizer, req, serve_options(), model.spec_tokens(0))) {
        while (live && model.spec_advance()) {
            const auto & ids = model.spec_tokens(0);  // used before the next advance only
            observe_spec_tokens(req.observation, model, 0, ids.size());
            if (guard.check(ids)) break;
            const bool ended = end.reached(tokenizer, ids);
            const bool cut = check_thinking_budget(budget_guard, tokenizer, req, serve_options(), ids);
            if (cut && ids.size() > size_t(budget_guard.cut_at)) {
                std::vector<uint32_t> clipped(ids.begin(), ids.begin() + std::ptrdiff_t(budget_guard.cut_at));
                if (!on_tokens(clipped)) { if (req.observation) req.observation->finish("cancelled"); model.spec_stop(); aborted = true; break; }
                break;
            }
            if (!on_tokens(ids)) { if (req.observation) req.observation->finish("cancelled"); model.spec_stop(); aborted = true; break; }
            if (ended || cut) break;
            if (req.is_cancelled && req.is_cancelled()) { if (req.observation) req.observation->finish("cancelled"); model.spec_stop(); aborted = true; break; }
        }
    }
    uint64_t st[5] = {};
    finish(tokenizer, req, model.spec_finish(st), result, budget_guard.tripped ? budget_guard.cut_at : 0u);
    if (aborted) result.finish_reason = "cancelled";
    set_timings(result, st);
    return result;
}

} // namespace tqserve
