#pragma once
// Incremental prefix-cached prompt encoder for chat prompts, preserving literal_ranges semantics.
#include "tqllm/tokenizer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tqserve {

inline bool in_literal_range(const std::vector<std::pair<size_t, size_t>> * ranges, size_t pos, size_t len) {
    if (!ranges || ranges->empty()) return false;
    const size_t end = pos + len;
    auto it = std::lower_bound(ranges->begin(), ranges->end(), pos,
                               [](const std::pair<size_t, size_t> & r, size_t p) { return r.second <= p; });
    return it != ranges->end() && it->first < end && it->second > pos;
}

inline bool cut_inside_literal_range(const std::vector<std::pair<size_t, size_t>> * ranges, size_t cut) {
    if (!ranges || ranges->empty() || cut == 0) return false;
    auto it = std::upper_bound(ranges->begin(), ranges->end(), cut,
                               [](size_t p, const std::pair<size_t, size_t> & r) { return p < r.second; });
    return it != ranges->end() && it->first < cut && cut < it->second;
}

inline bool literal_prefix_equal(const std::vector<std::pair<size_t, size_t>> & cached,
                                 const std::vector<std::pair<size_t, size_t>> * current, size_t cut) {
    const std::vector<std::pair<size_t, size_t>> empty;
    const auto & cur = current ? *current : empty;
    size_t ia = 0, ib = 0;
    while (ia < cached.size() && cached[ia].first >= cut) ++ia;
    while (ib < cur.size() && cur[ib].first >= cut) ++ib;
    while (ia < cached.size() && ib < cur.size()) {
        if (cached[ia].first >= cut || cur[ib].first >= cut) break;
        const size_t a_hi = std::min(cached[ia].second, cut);
        const size_t b_hi = std::min(cur[ib].second, cut);
        if (cached[ia].first != cur[ib].first || a_hi != b_hi) return false;
        ++ia;
        ++ib;
    }
    return (ia >= cached.size() || cached[ia].first >= cut) && (ib >= cur.size() || cur[ib].first >= cut);
}

inline std::vector<std::pair<size_t, size_t>> suffix_literal_ranges(
    const std::vector<std::pair<size_t, size_t>> * ranges, size_t cut_byte) {
    std::vector<std::pair<size_t, size_t>> out;
    if (!ranges || ranges->empty()) return out;
    if (cut_byte == 0) return *ranges;
    auto it = std::lower_bound(ranges->begin(), ranges->end(), cut_byte,
                               [](const std::pair<size_t, size_t> & r, size_t c) { return r.second <= c; });
    for (; it != ranges->end(); ++it)
        out.emplace_back(std::max(it->first, cut_byte) - cut_byte, it->second - cut_byte);
    return out;
}

template <class Tok>
inline std::vector<uint32_t> encode_prompt_cached_with(
    const Tok & tokenizer, const std::string & text,
    const std::vector<std::pair<size_t, size_t>> * literal_ranges = nullptr) {
    static constexpr std::string_view kTag = "<|im_start|>";
    if (text.size() < 4096) return tokenizer.encode(text, tqllm::Tokenizer::Specials::all, nullptr, literal_ranges);
    const uint32_t im_start = tokenizer.special_id(std::string(kTag));
    if (im_start == ~0u) return tokenizer.encode(text, tqllm::Tokenizer::Specials::all, nullptr, literal_ranges);
    struct Entry {
        const Tok * tok = nullptr;
        std::string text;
        std::vector<std::pair<size_t, size_t>> literal_ranges;
        std::vector<uint32_t> ids;
        std::vector<std::pair<size_t, size_t>> cuts;
    };
    static constexpr size_t kMaxCacheEntries = 16;
    static std::mutex mu;
    static std::vector<Entry> cache;
    size_t cut_byte = 0, cut_tok = 0;
    std::vector<uint32_t> prefix_ids;
    std::vector<std::pair<size_t, size_t>> prefix_cuts;
    {
        std::lock_guard<std::mutex> lk(mu);
        for (const auto & e : cache) {
            if (e.tok != &tokenizer) continue;
            for (auto it = e.cuts.rbegin(); it != e.cuts.rend(); ++it) {
                const auto [cb, ct] = *it;
                if (cb <= cut_byte || cb + kTag.size() > text.size() || cb > e.text.size()) continue;
                if (text.compare(cb, kTag.size(), kTag.data(), kTag.size()) != 0) continue;
                if (cut_inside_literal_range(literal_ranges, cb) ||
                    in_literal_range(literal_ranges, cb, kTag.size()) ||
                    std::memcmp(e.text.data(), text.data(), cb) != 0 ||
                    !literal_prefix_equal(e.literal_ranges, literal_ranges, cb))
                    continue;
                cut_byte = cb;
                cut_tok = ct;
                prefix_ids.assign(e.ids.begin(), e.ids.begin() + ptrdiff_t(ct));
                prefix_cuts.clear();
                for (const auto & pc : e.cuts) if (pc.first < cb) prefix_cuts.push_back(pc);
                break;
            }
        }
    }
    std::vector<uint32_t> suffix_ids;
    if (cut_byte == 0) {
        suffix_ids = tokenizer.encode(text, tqllm::Tokenizer::Specials::all, nullptr, literal_ranges);
    } else if (literal_ranges && !literal_ranges->empty()) {
        const auto suf_ranges = suffix_literal_ranges(literal_ranges, cut_byte);
        suffix_ids = tokenizer.encode(text.substr(cut_byte), tqllm::Tokenizer::Specials::all, nullptr,
                                      suf_ranges.empty() ? nullptr : &suf_ranges);
    } else {
        suffix_ids = tokenizer.encode(text.substr(cut_byte), tqllm::Tokenizer::Specials::all, nullptr, nullptr);
    }
    std::vector<uint32_t> ids;
    ids.reserve(prefix_ids.size() + suffix_ids.size());
    ids.insert(ids.end(), prefix_ids.begin(), prefix_ids.end());
    ids.insert(ids.end(), suffix_ids.begin(), suffix_ids.end());
    std::vector<size_t> suf_bytes, suf_toks;
    for (size_t p = cut_byte; (p = text.find(kTag.data(), p, kTag.size())) != std::string::npos; p += kTag.size()) {
        if (!in_literal_range(literal_ranges, p, kTag.size())) suf_bytes.push_back(p);
    }
    for (size_t i = 0; i < suffix_ids.size(); ++i)
        if (suffix_ids[i] == im_start) suf_toks.push_back(cut_tok + i);
    if (suf_bytes.size() == suf_toks.size()) {
        for (size_t i = 0; i < suf_bytes.size(); ++i) prefix_cuts.emplace_back(suf_bytes[i], suf_toks[i]);
        auto lit_copy = literal_ranges ? *literal_ranges : std::vector<std::pair<size_t, size_t>>{};
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = cache.begin(); it != cache.end();) {
            if (it->tok == &tokenizer && it->text.size() <= text.size() &&
                std::memcmp(it->text.data(), text.data(), it->text.size()) == 0) {
                it = cache.erase(it);
            } else {
                ++it;
            }
        }
        cache.insert(cache.begin(),
                     Entry{&tokenizer, text, std::move(lit_copy), ids, std::move(prefix_cuts)});
        if (cache.size() > kMaxCacheEntries) cache.resize(kMaxCacheEntries);
    }
    return ids;
}

inline std::vector<uint32_t> encode_prompt_cached(
    const tqllm::Tokenizer & tokenizer, const std::string & text,
    const std::vector<std::pair<size_t, size_t>> * literal_ranges = nullptr) {
    return encode_prompt_cached_with(tokenizer, text, literal_ranges);
}

}  // namespace tqserve
