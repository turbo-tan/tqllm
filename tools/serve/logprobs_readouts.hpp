#pragma once
// First-token logprobs serialization and tqSense readout adapters (included by tools/serve/session.hpp).
#include "json_out.hpp"
#include "tqllm/model.hpp"
#include "tqllm/tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqserve {

// "logprobs":{...}, of the first generated token: chat {"content": [{token, logprob, bytes, top_logprobs}]}, completions
// {"tokens", "token_logprobs", "top_logprobs", "text_offset"}; both with "tqllm_token_logprobs": [{id, token, logprob}] for
// logprob_token_ids. Entries also carry the token "id" (tqLLM extension).
template <class FirstLpT>
inline void logprobs_json(std::string & out, const FirstLpT & f, bool chat) {
    auto num = [](double v) {
        if (!std::isfinite(v)) return std::string("null");
        char b[40];
        std::snprintf(b, sizeof b, "%.9g", v);
        return std::string(b);
    };
    auto entry = [&](const auto & t, bool bytes) {
        std::string e = "{\"id\":" + std::to_string(t.id) + ",\"token\":";
        jstr(e, t.token);
        e += ",\"logprob\":" + num(t.logprob);
        if (bytes) {
            e += ",\"bytes\":[";
            for (size_t i = 0; i < t.token.size(); ++i)
                e += (i ? "," : "") + std::to_string(unsigned(static_cast<unsigned char>(t.token[i])));
            e += "]";
        }
        return e;
    };
    out += "\"logprobs\":{";
    if (chat) {
        std::string c = entry(f.chosen, true) + ",\"top_logprobs\":[";
        for (size_t i = 0; i < f.top.size(); ++i) c += (i ? "," : "") + entry(f.top[i], true) + "}";
        out += "\"content\":[" + c + "]}]";
    } else {
        out += "\"tokens\":[";
        jstr(out, f.chosen.token);
        out += "],\"token_logprobs\":[" + num(f.chosen.logprob) + "],\"top_logprobs\":[{";
        for (size_t i = 0; i < f.top.size(); ++i) {
            if (i) out.push_back(',');
            jstr(out, f.top[i].token);
            out += ":" + num(f.top[i].logprob);
        }
        out += "}],\"text_offset\":[0]";
    }
    out += ",\"tqllm_token_logprobs\":[";
    for (size_t i = 0; i < f.asked.size(); ++i) out += (i ? "," : "") + entry(f.asked[i], false) + "}";
    out += "]},";
}

// the first generated token's logprobs (req.top_logprobs >= 0), on the engine thread right after spec_begin: log-softmax
// over the full vocabulary of the logits the engine picked it from. An engine that cannot give them fails the request.
template <class ReqT, class ResultT>
inline void read_first_logprobs(const tqllm::Tokenizer & tokenizer, tqllm::Model & model, const ReqT & req,
                                uint32_t chosen, ResultT & r) {
    if (req.top_logprobs < 0) return;
    std::vector<float> lg;
    if (!model.first_logits(lg))
        throw std::runtime_error("logprobs: this model cannot return its logits (it needs a full-vocabulary LM head and no drafter or MTP)");
    double mx = -INFINITY;
    for (float v : lg) mx = std::max(mx, double(v));
    double z = 0;
    for (float v : lg) z += std::exp(double(v) - mx);
    const double lse = mx + std::log(z);
    auto make = [&](uint32_t id) {
        using TokLp = decltype(r.first.chosen);
        TokLp t;
        t.id = id;
        t.logprob = id < lg.size() ? double(lg[id]) - lse : -INFINITY;
        t.token = tokenizer.decode({id});
        return t;
    };
    for (uint32_t id : req.logprob_ids)
        if (id >= lg.size()) throw std::invalid_argument("logprob_token_ids: " + std::to_string(id) + " is outside the vocabulary");
    r.first.chosen = make(chosen);
    std::vector<uint32_t> order(lg.size());
    for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
    const size_t k = std::min<size_t>(size_t(req.top_logprobs), order.size());
    std::partial_sort(order.begin(), order.begin() + long(k), order.end(),
                      [&](uint32_t a, uint32_t b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    for (size_t i = 0; i < k; ++i) r.first.top.push_back(make(order[i]));
    for (uint32_t id : req.logprob_ids) r.first.asked.push_back(make(id));
    r.first.ok = true;
}

// readouts: hand them to the engine before spec_begin, read them right after it (engine thread)
template <class ReqT>
inline void begin_readouts(tqllm::Model & model, const ReqT & req) {
    std::vector<uint32_t> pos;
    std::vector<std::vector<uint32_t>> ids;
    for (const auto & r : req.readouts) pos.push_back(r.pos), ids.push_back(r.ids);
    if (!pos.empty() && !model.set_readouts(pos, ids)) throw std::runtime_error("readouts: this model cannot return them");
}

template <class ReqT, class ResultT>
inline void read_readouts(tqllm::Model & model, const ReqT & req, ResultT & r) {
    if (req.readouts.empty()) return;
    if (!model.readout_logprobs(r.readout_lp)) throw std::runtime_error("readouts: the engine returned none");
    r.readouts = req.readouts;
}

}  // namespace tqserve
