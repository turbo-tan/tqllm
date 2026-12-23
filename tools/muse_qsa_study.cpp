// muse-qsa-study (debug, #324): --qsa-from decode against dense attention on the same tokens, the prompt read dense once.
// [TQLLM_DEBUG=muse_qsa:INDEXER.gguf] muse-qsa-study MODEL.gguf TASK.json OUT.jsonl BUDGET...
// TASK.json: {"doc": [ids], "tail": [ids that follow doc in the text], "questions": [{"name", "ids", "max"}], "stop": [ids]}
// OUT.jsonl: one object per answer and budget; "tail": KL(dense || sparse) and same top token on the text's own next tokens,
// "answers": the same on the tokens of dense attention's greedy answer; then the sparse path's own greedy answer.
#include "muse_qsa.hpp"
#include "tqllm/model.hpp"
#include <third_party/nlohmann/json.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Ids = std::vector<uint32_t>;

namespace {
constexpr int kBlock = 16;

struct Run {
    tqllm::Model & m;
    size_t V;
    // logits after each token of `ids` (written at pos ..), appended to `out` when given; returns the last greedy token
    uint32_t feed(const Ids & ids, uint32_t pos, std::vector<float> * out) {
        uint32_t last = 0;
        for (size_t i = 0; i < ids.size(); i += kBlock) {
            const Ids b(ids.begin() + long(i), ids.begin() + long(std::min(ids.size(), i + kBlock)));
            Ids next;
            m.verify(b, pos + uint32_t(i), next);
            last = next.back();
            if (!out) continue;
            const size_t at = out->size();
            out->resize(at + b.size() * V);
            if (cudaMemcpy(out->data() + at, m.verify_logits(), b.size() * V * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
                throw std::runtime_error("logits copy failed");
        }
        return last;
    }
};

struct Kl {
    double sum = 0, worst = 0, nll_ref = 0, nll = 0;  // nll: of the text's real next token, dense and policy
    int n = 0, same = 0;
    std::vector<float> each;
};
// next[r]: the token that follows row r (the last row may have none)
Kl compare(const std::vector<float> & ref, const std::vector<float> & got, size_t V, const Ids & next) {
    if (ref.size() != got.size()) throw std::runtime_error("logit rows differ");
    Kl k;
    for (size_t r = 0; r < ref.size(); r += V) {
        const float * a = ref.data() + r, * b = got.data() + r;
        const size_t ia = size_t(std::max_element(a, a + V) - a), ib = size_t(std::max_element(b, b + V) - b);
        double za = 0, zb = 0;
        for (size_t i = 0; i < V; ++i) za += std::exp(double(a[i] - a[ia])), zb += std::exp(double(b[i] - b[ib]));
        const double la = double(a[ia]) + std::log(za), lb = double(b[ib]) + std::log(zb);
        double kl = 0;
        for (size_t i = 0; i < V; ++i) {
            const double pa = double(a[i]) - la;
            if (pa > -30) kl += std::exp(pa) * (pa - (double(b[i]) - lb));
        }
        if (!std::isfinite(kl)) throw std::runtime_error("KL is not finite");
        if (r / V < next.size()) k.nll_ref += la - double(a[next[r / V]]), k.nll += lb - double(b[next[r / V]]);
        k.each.push_back(float(kl));
        k.sum += kl, k.worst = std::max(k.worst, kl), k.same += ia == ib, ++k.n;
    }
    return k;
}
std::string row(const Kl & k) {
    char t[256];
    const double n = std::max(1, k.n);
    std::vector<float> e = k.each;
    std::sort(e.begin(), e.end());
    std::snprintf(t, sizeof t, "{\"kl\":%.6g,\"median\":%.6g,\"p90\":%.6g,\"worst\":%.6g,\"same_top\":%.6g,\"nll_dense\":%.6g,\"nll\":%.6g,\"n\":%d}",
                  k.sum / n, e.empty() ? 0. : double(e[e.size() / 2]), e.empty() ? 0. : double(e[e.size() * 9 / 10]), k.worst, k.same / n,
                  k.nll_ref / n, k.nll / n, k.n);
    return t;
}
std::string list(const Ids & v) {
    std::string t = "[";
    for (size_t i = 0; i < v.size(); ++i) t += (i ? "," : "") + std::to_string(v[i]);
    return t + "]";
}
Ids ids(const tqllm::Json & o, const char * key) {
    const auto * a = o.get(key);
    if (!a || a->kind != tqllm::Json::Array) throw std::runtime_error(std::string("TASK.json: no list ") + key);
    Ids v;
    for (const auto & x : a->arr) v.push_back(uint32_t(x.num));
    return v;
}
struct Question { std::string name; Ids ids; int max; };
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
}  // namespace

int main(int argc, char ** argv) try {
    if (argc < 5) throw std::invalid_argument("usage: muse-qsa-study MODEL.gguf TASK.json OUT.jsonl BUDGET...");
    std::stringstream in;
    in << std::ifstream(argv[2]).rdbuf();
    const std::string source = in.str();
    const tqllm::Json task = tqllm::parse_json(source);
    const Ids doc = ids(task, "doc"), tail = ids(task, "tail"), stop = ids(task, "stop");
    std::vector<Question> questions;
    for (const auto & q : task.get("questions")->arr) questions.push_back({q.get("name")->str, ids(q, "ids"), int(q.get("max")->num)});
    const uint32_t L = uint32_t(doc.size());
    tqllm::EngineOptions o;
    o.kv = "bf16";
    o.qsa_from = 4096;
    tqllm::Model m(argv[1], "", (L + 4096 + 255) / 256 * 256, 1, o);
    m.set_full_logits(true);
    Run run{m, m.vocab_size()};
    auto & rule = tqllm::muse_qsa_override();
    std::ofstream out(argv[3]);
    auto put = [&](const std::string & line) { out << line << std::endl; };
    auto prefill = [&] {
        const double t = now();
        m.prefill_state(doc, 0), m.synchronize();
        return now() - t;
    };
    std::vector<float> tail_ref;
    std::vector<std::vector<float>> answer_ref(questions.size());
    std::vector<Ids> answers(questions.size());
    auto is_stop = [&](uint32_t t) { return std::find(stop.begin(), stop.end(), t) != stop.end(); };
    auto answer = [&](size_t i, std::vector<float> * logits) {
        const Ids & q = questions[i].ids;
        uint32_t t = run.feed(q, L, nullptr);
        Ids a;
        for (int k = 0; k < questions[i].max; ++k) {
            a.push_back(t);
            if (is_stop(t)) break;
            t = run.feed({t}, L + uint32_t(q.size() + a.size()) - 1, logits);
        }
        return a;
    };
    auto put_answer = [&](const std::string & policy, size_t i, const Ids & a, const std::string & kl) {
        put("{\"answer\":\"" + questions[i].name + "\",\"policy\":\"" + policy + "\",\"ids\":" + list(a) + (kl.empty() ? "" : ",\"kl\":" + kl) + "}");
    };

    rule.from = 0;  // dense: the reference
    const double dense_s = prefill();
    put("{\"length\":" + std::to_string(L) + ",\"dense_prefill_s\":" + std::to_string(dense_s) + "}");
    run.feed(tail, L, &tail_ref);
    for (size_t i = 0; i < questions.size(); ++i) {
        answers[i] = answer(i, &answer_ref[i]);
        put_answer("dense", i, answers[i], "");
    }
    std::fprintf(stderr, "dense done, prefill %.0f s\n", dense_s);

    rule.from = 4096;
    for (const std::string & p : std::vector<std::string>(argv + 4, argv + argc)) {
        rule.budget = std::stoi(p);
        const double t = now();
        std::vector<float> got;
        run.feed(tail, L, &got);
        const Kl on_tail = compare(tail_ref, got, run.V, Ids(tail.begin() + 1, tail.end()));
        Kl all;
        for (size_t i = 0; i < questions.size(); ++i) {
            const Ids & q = questions[i].ids;
            std::string kl;
            if (const size_t n = answer_ref[i].size() / run.V) {
                got.clear();
                run.feed(q, L, nullptr);
                run.feed(Ids(answers[i].begin(), answers[i].begin() + long(n)), L + uint32_t(q.size()), &got);
                const Kl k = compare(answer_ref[i], got, run.V, Ids(answers[i].begin() + 1, answers[i].end()));
                kl = row(k);
                all.nll_ref += k.nll_ref, all.nll += k.nll, all.each.insert(all.each.end(), k.each.begin(), k.each.end());
                all.sum += k.sum, all.n += k.n, all.same += k.same, all.worst = std::max(all.worst, k.worst);
            }
            put_answer(p, i, answer(i, nullptr), kl);
        }
        put("{\"policy\":\"" + p + "\",\"tail\":" + row(on_tail) + ",\"tail_each\":" + [&] {
            std::string t = "[";
            for (float v : on_tail.each) t += (t.size() > 1 ? "," : "") + std::to_string(v);
            return t + "]";
        }() + ",\"answers\":" + row(all) + "}");
        std::fprintf(stderr, "%-22s tail KL %.4f top %.3f | answers KL %.4f top %.3f | %.0f s\n", p.c_str(), on_tail.sum / on_tail.n,
                     double(on_tail.same) / on_tail.n, all.sum / std::max(1, all.n), double(all.same) / std::max(1, all.n), now() - t);
    }
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "muse-qsa-study: %s\n", e.what());
    return 1;
}
