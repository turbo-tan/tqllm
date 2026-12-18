#pragma once
// tqSense readouts (/v1/completions extension): "readouts": [{"pos": i, "ids": [...]}, ...] returns, from the one prefill of
// the prompt, the next-token log-probs at each prompt position i (log-softmax over the full vocabulary, read at ids), the
// numbers a one-token request on prompt[:i + 1] gives. "prompt": [[ids], [ids], ...] with "readouts": [[...], [...], ...]
// runs several prompts in one call (choices[k] answers prompt k). Pure parsing and JSON: no engine, no CUDA.
#include <third_party/nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace tqserve {

struct Readout {
    uint32_t pos = 0;
    std::vector<uint32_t> ids;
};

inline bool read_token_id(const tqllm::Json & v, uint32_t & out) {
    if (v.kind != tqllm::Json::Number || v.num < 0 || v.num > 4294967295.0 || std::floor(v.num) != v.num) return false;
    out = uint32_t(v.num);
    return true;
}

// one prompt's readouts; prompt_size > 0: positions must lie inside it
inline bool parse_readouts(const tqllm::Json & v, size_t prompt_size, std::vector<Readout> & out, std::string & err) {
    out.clear();
    if (v.kind != tqllm::Json::Array || v.arr.empty() || v.arr.size() > 4096) {
        err = "\"readouts\" must be a non-empty array of up to 4096 {\"pos\", \"ids\"} objects";
        return false;
    }
    for (const auto & r : v.arr) {
        const auto * pos = r.kind == tqllm::Json::Object ? r.get("pos") : nullptr;
        const auto * ids = r.kind == tqllm::Json::Object ? r.get("ids") : nullptr;
        Readout ro;
        if (!pos || !read_token_id(*pos, ro.pos) || !ids || ids->kind != tqllm::Json::Array || ids->arr.size() > 4096) {
            err = "each readout must be {\"pos\": <prompt token index>, \"ids\": [<up to 4096 token ids>]}";
            return false;
        }
        if (prompt_size && ro.pos >= prompt_size) {
            err = "readout position " + std::to_string(ro.pos) + " is outside the " + std::to_string(prompt_size) + "-token prompt";
            return false;
        }
        for (const auto & id : ids->arr) {
            uint32_t t = 0;
            if (!read_token_id(id, t)) { err = "readout \"ids\" must hold token ids"; return false; }
            ro.ids.push_back(t);
        }
        out.push_back(std::move(ro));
    }
    return true;
}

// "prompt" as a list of token-id lists, "readouts" as one list per prompt (or none)
inline bool parse_readout_batch(const tqllm::Json & prompt, const tqllm::Json * readouts, std::vector<std::vector<uint32_t>> & prompts,
                                std::vector<std::vector<Readout>> & ro, std::string & err) {
    prompts.clear();
    ro.clear();
    if (prompt.kind != tqllm::Json::Array || prompt.arr.empty() || prompt.arr.size() > 1024) {
        err = "\"prompt\" must be a list of up to 1024 token-id lists";
        return false;
    }
    const bool with = readouts && readouts->kind != tqllm::Json::Null;
    if (with && (readouts->kind != tqllm::Json::Array || readouts->arr.size() != prompt.arr.size())) {
        err = "\"readouts\" must hold one list per prompt";
        return false;
    }
    for (size_t k = 0; k < prompt.arr.size(); ++k) {
        const auto & p = prompt.arr[k];
        std::vector<uint32_t> ids;
        if (p.kind != tqllm::Json::Array || p.arr.empty()) { err = "each prompt must be a non-empty list of token ids"; return false; }
        for (const auto & v : p.arr) {
            uint32_t t = 0;
            if (!read_token_id(v, t)) { err = "each prompt must be a non-empty list of token ids"; return false; }
            ids.push_back(t);
        }
        std::vector<Readout> r;
        if (with && !parse_readouts(readouts->arr[k], ids.size(), r, err)) return false;
        prompts.push_back(std::move(ids));
        ro.push_back(std::move(r));
    }
    return true;
}

// ,"readouts":[{"pos":p,"logprobs":[{"id":i,"logprob":x}, ...]}, ...]  (lp[r][j]: readout r's ids[j])
inline void readouts_json(std::string & out, const std::vector<Readout> & ro, const std::vector<std::vector<double>> & lp) {
    auto num = [](double v) { if (!std::isfinite(v)) return std::string("null"); char b[40]; std::snprintf(b, sizeof b, "%.9g", v); return std::string(b); };
    out += "\"readouts\":[";
    for (size_t r = 0; r < ro.size(); ++r) {
        out += (r ? ",{\"pos\":" : "{\"pos\":") + std::to_string(ro[r].pos) + ",\"logprobs\":[";
        for (size_t j = 0; j < ro[r].ids.size(); ++j)
            out += (j ? ",{\"id\":" : "{\"id\":") + std::to_string(ro[r].ids[j]) + ",\"logprob\":" +
                   (r < lp.size() && j < lp[r].size() ? num(lp[r][j]) : std::string("null")) + "}";
        out += "]}";
    }
    out += "],";
}

}  // namespace tqserve
