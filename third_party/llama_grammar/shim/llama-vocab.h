#pragma once
// tqLLM shim: the vocabulary as the grammar reads it (filled from tqllm::Tokenizer, src/spec/grammar_constraint.cpp).
#include "llama.h"
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct llama_vocab {
    std::vector<std::string> pieces;  // the bytes each id writes; "" for a special token and an unused id
    std::vector<uint8_t> eog;         // ends the reply
    std::unordered_map<std::string, llama_token> specials;
    std::unordered_set<llama_token> special_ids;
    std::string none;
    const std::string & token_to_piece(llama_token id) const { return id >= 0 && size_t(id) < pieces.size() ? pieces[size_t(id)] : none; }
    bool is_eog(llama_token id) const { return id >= 0 && size_t(id) < eog.size() && eog[size_t(id)]; }
    bool is_special(llama_token id) const { return special_ids.count(id) != 0; }
    // GBNF <token>: only ever one special token by its text
    int32_t tokenize(const char * s, int32_t n, llama_token * out, int32_t, bool, bool) const {
        const auto it = specials.find(std::string(s, size_t(n)));
        if (it == specials.end()) return 0;
        *out = it->second;
        return 1;
    }
};
