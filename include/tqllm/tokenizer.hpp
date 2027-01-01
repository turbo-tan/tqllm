#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
namespace tqllm {
class Tokenizer {
public:
    void load(const std::string & path);  // tokenizer.tqtok, or a GGUF model file (its tokenizer.ggml.* metadata)
    std::vector<uint32_t> encode(const std::string & text) const;
    // Which added tokens are matched atomically in the text: all (encode() above), user-defined ones only
    // (HF split_special_tokens=True: embedding inputs), or none (literal text without special-token injection).
    enum class Specials { all, user_only, none };
    // offsets (optional): per id, the byte range [begin, end) of the text it covers.
    // literal_ranges (optional): sorted non-overlapping byte ranges [begin, end) where special-token spellings are
    // treated as ordinary literal text (single-pass encoding preserving BPE and SPM boundaries).
    std::vector<uint32_t> encode(const std::string & text, Specials specials,
                                 std::vector<std::pair<uint32_t, uint32_t>> * offsets = nullptr,
                                 const std::vector<std::pair<size_t, size_t>> * literal_ranges = nullptr) const;
    std::string decode(const std::vector<uint32_t> & ids) const;
    // fill the piece cache with every ordinary vocabulary piece (most words of real text are one), so the first request
    // does not pay the merges; returns the entries added. Parallel; seconds at load for a 250K vocabulary.
    size_t warm_cache(unsigned threads = 0) const;
    // piece cache entries now / the most it holds (above the vocabulary, so warming never fills it; an overfull cache drops
    // a quarter of its entries, not all of them)
    size_t piece_cache_size() const;
    size_t piece_cache_capacity() const;
    uint32_t eos_id() const { return eos_id_; }
    uint32_t bos_id() const { return bos_id_; }
    bool add_bos() const { return add_bos_; }
    // the vocabulary text of a token ("<bos>" for Gemma's BOS), "" for an id outside it: the bos_token / eos_token a
    // chat template is rendered with
    std::string piece(uint32_t id) const {
        if (id < id_to_piece_.size() && !id_to_piece_[id].empty()) return id_to_piece_[id];
        for (const auto & [text, sid] : special_to_id_)  // control / user-defined tokens are only in the special map
            if (sid == id) return text;
        return {};
    }
    // end of generation: EOS, or the GGUF's end-of-turn / end-of-message ids when it names them (GLM ends a turn with
    // <|user|> / <|observation|>, not its EOS)
    bool is_eog(uint32_t id) const { return id == eos_id_ || id == eot_id_ || id == eom_id_; }
    size_t vocab_size() const { return id_to_piece_.size(); }
    const std::unordered_map<std::string, uint32_t> & specials() const { return special_to_id_; }
    // the id of a special token by its text, ~0u when the vocabulary has none
    uint32_t special_id(const std::string & text) const {
        const auto it = special_to_id_.find(text);
        return it == special_to_id_.end() ? ~0u : it->second;
    }
    // true iff `text` is a special token whose id is unique (not shared with another special or ordinary piece)
    // and does not occur as a substring of any longer special token (safe incremental-encoding cut boundary)
    bool is_safe_cut_special(const std::string & text) const;
    // unique per-load vocabulary identity (refreshed on every load(), shared by copies of an immutable tokenizer)
    uint64_t generation() const { return generation_; }
    // what the grammars read of this vocabulary: made by the first caller, kept until load(), shared by copies
    template <class Make> std::shared_ptr<const void> grammar_vocab(Make && make) const {
        const auto g = grammar_;
        std::lock_guard<std::mutex> lk(g->m);
        if (!g->vocab) g->vocab = make();
        return g->vocab;
    }
private:
    std::vector<std::string> id_to_piece_;
    std::unordered_map<std::string, uint32_t> piece_to_id_;
    std::unordered_map<std::string, uint32_t> special_to_id_;
    struct SpecialTrie;
    std::shared_ptr<const SpecialTrie> special_trie_;
    static uint64_t next_generation();
    uint64_t generation_ = next_generation();
    std::vector<std::pair<std::string, std::string>> merges_;
    std::unordered_map<std::string, uint32_t> merge_rank_;
    std::vector<std::tuple<uint32_t, uint32_t, uint8_t>> unicode_ranges_;
    uint32_t eos_id_ = 151645, eot_id_ = UINT32_MAX, eom_id_ = UINT32_MAX, bos_id_ = UINT32_MAX;
    bool add_bos_ = false;
    bool is_letter(uint32_t cp) const;
    bool marks_in_letters_ = false;  // Qwen3.5 pre-tokenizer: \p{M} joins letter runs
    bool o200k_ = false;
    bool tekken_ = false;            // Pixtral / Tekken (Nemotron-3): o200k without contractions, single-digit \p{N}, ignore_merges
    bool tekken_num3_ = false;       // Tekken v15 (NemoChonk / Mistral 5): right-to-left 3-digit grouping \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
    bool digits3_ = false;           // GLM-4 / GLM-5 pre-tokenizer: digit runs of up to 3
    bool spm_ = false;               // Nanbeige (pre "nanbeige"): Llama-style BPE, Metaspace pre-tokenizer, <0xXX> byte fallback
    bool spm_bpe_ = false;           // Gemma 4 (model "gemma4"): SPM-style BPE (space -> U+2581, split on newlines, <0xXX> byte fallback)
    bool deepseek3_ = false;         // DeepSeek-V3 / V4 / V4.1 ("deepseek3", "deepseek-v3", "joyai-llm")
    bool ignore_merges_ = false;     // Qwen4 (pre "qwen4", tiktoken-style): a pre-token that is a vocabulary piece is one token
    bool tiktoken_ranks_ = false;    // tiktoken.model rank-based BPE: merge adjacent pairs by ascending rank of concatenation
    std::vector<std::tuple<uint32_t, uint32_t, uint8_t>> case_ranges_;  // 16 = Lu / Lt, 32 = Ll
    uint8_t letter_case(uint32_t cp) const;
    std::vector<std::string> pretokenize_o200k(const std::string & text) const;
    std::vector<std::string> pretokenize_deepseek3(const std::string & text) const;
    uint8_t category(uint32_t cp) const;
    void load_gguf(const std::string & path);
    std::vector<std::string> pretokenize(const std::string & text) const;
    std::vector<uint32_t> encode_piece(const std::string & piece, std::vector<uint32_t> * lens = nullptr) const;
    std::vector<uint32_t> encode_spm(const std::string & text, bool at_start) const;
    std::vector<uint32_t> merge_piece(const std::string & piece, std::vector<uint32_t> * lens) const;
    // BPE result per pre-token piece (ids and the bytes each covers): words repeat, the merge loop is the tokenizer's
    // cost. Shared by copies; readers in parallel (tqserve request threads).
    struct PieceCache {
        std::shared_mutex m;
        std::unordered_map<std::string, std::pair<std::vector<uint32_t>, std::vector<uint32_t>>> map;
    };
    std::shared_ptr<PieceCache> cache_ = std::make_shared<PieceCache>();
    struct GrammarVocab { std::mutex m; std::shared_ptr<const void> vocab; };
    std::shared_ptr<GrammarVocab> grammar_ = std::make_shared<GrammarVocab>();
};
}
