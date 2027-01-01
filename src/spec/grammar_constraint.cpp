// GBNF grammars on the sampler (llama.cpp's engine, third_party/llama_grammar).
#include "tqllm/grammar.hpp"
#include "json-schema-to-grammar.h"
#include "llama-grammar.h"
#include "llama-impl.h"
#include "llama-vocab.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <thread>

std::string & gbnf_last_error() { static thread_local std::string e; return e; }

namespace tqllm {
namespace {
// stacks walked in one call; a JSON schema needs hundreds, an enum of 5,000 strings a million
constexpr size_t kGrammarWork = size_t(1) << 23;
template <class F> void limited(F && f) {
    gbnf_work_left = kGrammarWork;
    try { f(); }
    catch (const std::bad_alloc &) { throw; }
    catch (const std::exception & e) { throw ConstraintError(std::string("grammar: ") + e.what()); }
}

// the vocabulary in bytes: read once per tokenizer (a decode per id), shared by every grammar after that
std::shared_ptr<const llama_vocab> read_vocab(const Tokenizer & tok) {
    static std::mutex mu;
    static const Tokenizer * of = nullptr;
    static size_t of_size = 0;
    static std::shared_ptr<const llama_vocab> kept;
    std::lock_guard<std::mutex> lk(mu);
    const size_t n = tok.vocab_size();
    if (kept && of == &tok && of_size == n) return kept;
    auto v = std::make_shared<llama_vocab>();
    v->pieces.resize(n); v->eog.assign(n, 0);
    const size_t workers = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 8);
    std::vector<std::thread> pool;
    for (size_t w = 0; w < workers; ++w)
        pool.emplace_back([&, w] {
            for (size_t i = n * w / workers; i < n * (w + 1) / workers; ++i) v->pieces[i] = tok.decode({uint32_t(i)});
        });
    for (auto & t : pool) t.join();
    for (size_t i = 0; i < n; ++i) v->eog[i] = tok.is_eog(uint32_t(i));
    for (const auto & [text, id] : tok.specials()) {
        v->specials[text] = llama_token(id); v->special_ids.insert(llama_token(id));
        // the engine ends a reply on both, whichever of them the file names as its end tokens
        if ((text == "<|im_end|>" || text == "<|endoftext|>") && size_t(id) < n) v->eog[size_t(id)] = 1;
    }
    kept = v; of = &tok; of_size = n;
    return kept;
}

struct FreeGrammar { void operator()(llama_grammar * g) const { llama_grammar_free_impl(g); } };
using Grammar = std::unique_ptr<llama_grammar, FreeGrammar>;

bool blank(const std::string & s) { return !s.empty() && s.find_first_not_of(" \t\r\n") == std::string::npos; }

class GrammarConstraint final : public TokenConstraint {
public:
    GrammarConstraint(std::shared_ptr<const llama_vocab> v, Grammar g, const GrammarOptions & o)
        : vocab_(std::move(v)), grammar_(std::move(g)), o_(o), at_(o.start_after >= 0 ? At::thinking : At::start) {}
    std::unique_ptr<TokenConstraint> clone() const override {
        auto c = std::make_unique<GrammarConstraint>(vocab_, Grammar(llama_grammar_clone_impl(*grammar_)), o_);
        c->at_ = at_;
        return c;
    }
    bool accept(uint32_t token) override {
        const int id = int(token);
        uint8_t ok = 0;
        allowed(&id, 1, &ok);
        if (!ok) return false;
        if (at_ == At::free) return true;
        if (at_ == At::thinking) { if (id == o_.start_after) at_ = At::gap; return true; }
        if (vocab_->is_eog(id)) { at_ = At::ended; return true; }
        if (opens_free(id)) { at_ = At::free; return true; }
        const auto & piece = vocab_->token_to_piece(id);
        if (at_ == At::gap && blank(piece)) { at_ = At::start; return true; }
        at_ = At::inside;
        limited([&] { llama_grammar_accept_token(*grammar_, id, piece); });
        return true;
    }
    void allowed(const int * ids, size_t n, uint8_t * keep) const override {
        if (at_ == At::free) { std::fill(keep, keep + n, uint8_t(1)); return; }
        if (at_ == At::thinking || at_ == At::ended) {
            for (size_t i = 0; i < n; ++i) keep[i] = vocab_->is_eog(ids[i]) == (at_ == At::ended);
            return;
        }
        static thread_local std::vector<llama_token_data> data;
        data.clear();
        for (size_t i = 0; i < n; ++i) data.push_back({ids[i], 0.f, 0.f});
        llama_token_data_array a{data.data(), n, -1, false};
        limited([&] { llama_grammar_apply_impl(*grammar_, &a); });
        for (size_t i = 0; i < n; ++i)
            keep[i] = data[i].logit == 0.f || opens_free(ids[i]) || (at_ == At::gap && blank(vocab_->token_to_piece(ids[i])));
    }
private:
    enum class At { thinking, gap, start, inside, free, ended };
    bool opens_free(int id) const { return o_.or_free_from >= 0 && id == o_.or_free_from && (at_ == At::gap || at_ == At::start); }
    std::shared_ptr<const llama_vocab> vocab_;  // the grammar reads it: outlives grammar_
    Grammar grammar_;
    GrammarOptions o_;
    At at_;
};
}  // namespace

std::string json_schema_to_gbnf(const std::string & schema_json) {
    return json_schema_to_grammar(common_json::parse(schema_json));
}

std::shared_ptr<const TokenConstraint> make_grammar(const Tokenizer & tokenizer, const std::string & gbnf, const GrammarOptions & o) {
    auto vocab = read_vocab(tokenizer);
    gbnf_last_error().clear(); gbnf_work_left = kGrammarWork;
    Grammar g(llama_grammar_init_impl(vocab.get(), gbnf.c_str(), "root", false, nullptr, 0, nullptr, 0));
    if (!g) {
        auto why = gbnf_last_error();
        while (!why.empty() && (why.back() == '\n' || why.back() == ' ')) why.pop_back();
        throw std::runtime_error(why.empty() ? "the grammar does not parse" : why);
    }
    return std::make_shared<GrammarConstraint>(std::move(vocab), std::move(g), o);
}
}  // namespace tqllm
