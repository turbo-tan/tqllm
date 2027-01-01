#pragma once
// llama.cpp's GBNF grammars and its JSON-schema converter (third_party/llama_grammar) as a TokenConstraint.
#include "tqllm/token_constraint.hpp"
#include "tqllm/tokenizer.hpp"
#include <string>

namespace tqllm {
// the GBNF grammar of a JSON schema (JSON text); throws std::runtime_error when the schema is invalid or has no grammar
std::string json_schema_to_gbnf(const std::string & schema_json);

struct GrammarOptions {
    // >= 0: the reply opens inside a thinking block. The grammar starts after this token (the closing tag) and one token of
    // white space, which the chat templates write between the two; the thinking itself is free, but cannot end the reply
    int64_t start_after = -1;
    // >= 0: the reply may be a tool call instead, opened by this token; it is free from there
    int64_t or_free_from = -1;
};
// throws std::runtime_error with the reason when the grammar does not parse (its start rule is "root")
std::shared_ptr<const TokenConstraint> make_grammar(const Tokenizer & tokenizer, const std::string & gbnf, const GrammarOptions & o = {});
}  // namespace tqllm
