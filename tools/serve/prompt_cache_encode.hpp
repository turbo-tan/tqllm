#pragma once
// Incremental prefix-cached prompt encoder for chat prompts, preserving literal_ranges semantics.
#include "tqllm/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tqserve {

enum class TurnOpenerKind : uint8_t { none, bare, role_user, muse };

struct PromptCutTag {
    std::string_view text;
    TurnOpenerKind opener = TurnOpenerKind::none;
};

// Pairwise prefix- and substring-free turn-boundary special tokens across supported chat templates:
// ChatML/Qwen/Inkling/Nanbeige/Nemotron, Mistral/NemoChonk Tekken, DeepSeek-V4.1, GLM-4/5, Muse, Gemma 2/3/4.
inline constexpr std::array<PromptCutTag, 15> kPromptCutTags = {{
    {"<|im_start|>", TurnOpenerKind::role_user},
    {"[INST]", TurnOpenerKind::bare},
    {"[/INST]", TurnOpenerKind::none},
    {"[TOOL_RESULTS]", TurnOpenerKind::none},
    {"[/TOOL_RESULTS]", TurnOpenerKind::none},
    {"</s>", TurnOpenerKind::none},
    {"<\xEF\xBD\x9C" "User\xEF\xBD\x9C>", TurnOpenerKind::bare},
    {"<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>", TurnOpenerKind::none},
    {"<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>", TurnOpenerKind::none},
    {"<|user|>", TurnOpenerKind::bare},
    {"<|assistant|>", TurnOpenerKind::none},
    {"<|observation|>", TurnOpenerKind::none},
    {"<|start|>", TurnOpenerKind::muse},
    {"<|turn>", TurnOpenerKind::role_user},
    {"<start_of_turn>", TurnOpenerKind::role_user},
}};

// Matches Tokenizer::encode() range normalization: clamp to text_size, drop empty/inverted, sort, merge touching/overlapping.
inline bool is_canonical_literal_ranges(const std::vector<std::pair<size_t, size_t>> & ranges, size_t text_size) {
    size_t prev_end = 0;
    for (size_t i = 0; i < ranges.size(); ++i) {
        const auto [b, e] = ranges[i];
        if (b >= e || e > text_size) return false;
        if (i > 0 && b <= prev_end) return false;
        prev_end = e;
    }
    return true;
}

inline std::vector<std::pair<size_t, size_t>> normalize_literal_ranges(
    const std::vector<std::pair<size_t, size_t>> & ranges, size_t text_size) {
    std::vector<std::pair<size_t, size_t>> out;
    out.reserve(ranges.size());
    bool sorted = true;
    for (const auto & [b, e] : ranges) {
        const size_t lo = std::min(b, text_size);
        const size_t hi = std::min(e, text_size);
        if (lo >= hi) continue;
        if (!out.empty() && lo < out.back().first) sorted = false;
        out.emplace_back(lo, hi);
    }
    if (!sorted) std::sort(out.begin(), out.end());
    if (out.size() > 1) {
        size_t w = 0;
        for (size_t r = 1; r < out.size(); ++r) {
            if (out[r].first <= out[w].second) out[w].second = std::max(out[w].second, out[r].second);
            else out[++w] = out[r];
        }
        out.resize(w + 1);
    }
    return out;
}

// Requires canonical (strictly sorted, non-touching, non-empty) literal ranges.
inline bool in_literal_range(const std::vector<std::pair<size_t, size_t>> * ranges, size_t pos, size_t len) {
    if (!ranges || ranges->empty()) return false;
    const size_t end = pos + len;
    auto it = std::lower_bound(ranges->begin(), ranges->end(), pos,
                               [](const std::pair<size_t, size_t> & r, size_t p) { return r.second <= p; });
    return it != ranges->end() && it->first < end && it->second > pos;
}

// Largest prefix length <= limit over which two canonical literal-range vectors have identical byte masks.
inline size_t literal_lcp(const std::vector<std::pair<size_t, size_t>> & a,
                          const std::vector<std::pair<size_t, size_t>> * b_ptr, size_t limit) {
    const std::vector<std::pair<size_t, size_t>> empty;
    const auto & b = b_ptr ? *b_ptr : empty;
    size_t ia = 0, ib = 0;
    while (ia < a.size() && ib < b.size()) {
        const size_t a_lo = a[ia].first, b_lo = b[ib].first;
        if (a_lo >= limit && b_lo >= limit) return limit;
        if (a_lo != b_lo) return std::min(std::min(a_lo, b_lo), limit);
        const size_t a_hi = std::min(a[ia].second, limit);
        const size_t b_hi = std::min(b[ib].second, limit);
        if (a_hi != b_hi) return std::min(a_hi, b_hi);
        if (a_hi == limit) return limit;
        ++ia;
        ++ib;
    }
    if (ia < a.size() && a[ia].first < limit) return a[ia].first;
    if (ib < b.size() && b[ib].first < limit) return b[ib].first;
    return limit;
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

// Finds the user-turn opener immediately preceding a probe payload at byte offset `at`, validating that
// `text[p + tag.size() .. at)` is a recognized user-turn header (rejecting unrelated tags in assistant text).
inline size_t find_turn_opener_before(
    std::string_view text, size_t at,
    const std::vector<std::pair<size_t, size_t>> * literal_ranges = nullptr) {
    if (at > text.size()) at = text.size();
    auto is_ws = [](char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; };
    auto valid_header = [&](TurnOpenerKind kind, std::string_view gap) {
        constexpr size_t kMaxHeaderGap = 32;
        if (gap.size() > kMaxHeaderGap) return false;
        if (kind == TurnOpenerKind::bare) {
            for (char c : gap) if (!is_ws(c)) return false;
            return true;
        }
        if (kind == TurnOpenerKind::role_user) {
            size_t i = 0;
            while (i < gap.size() && is_ws(gap[i])) ++i;
            if (gap.size() - i < 4 || gap.compare(i, 4, "user") != 0) return false;
            for (i += 4; i < gap.size(); ++i) if (!is_ws(gap[i])) return false;
            return true;
        }
        if (kind == TurnOpenerKind::muse) {
            constexpr std::string_view kMsg = "<|message|>";
            return gap.size() >= 4 + kMsg.size() && gap.compare(0, 4, "user") == 0 &&
                   gap.compare(gap.size() - kMsg.size(), kMsg.size(), kMsg) == 0 &&
                   gap.find('\n') == std::string_view::npos;
        }
        return false;
    };
    auto overlaps_any_literal = [&](size_t pos, size_t len) {
        if (!literal_ranges || literal_ranges->empty()) return false;
        const size_t end = pos + len;
        for (const auto & [b, e] : *literal_ranges) {
            const size_t lo = std::min(b, text.size());
            const size_t hi = std::min(e, text.size());
            if (lo < hi && lo < end && hi > pos) return true;
        }
        return false;
    };
    constexpr size_t kWindow = 64;  // max opener length (15) + kMaxHeaderGap (32) + margin
    const size_t win_lo = (at > kWindow) ? (at - kWindow) : 0;
    const std::string_view window = text.substr(win_lo, at - win_lo);
    size_t best = std::string::npos;
    for (const auto & entry : kPromptCutTags) {
        if (entry.opener == TurnOpenerKind::none || entry.text.size() > window.size()) continue;
        size_t pos = window.size() - entry.text.size();
        for (;;) {
            const size_t rel = window.rfind(entry.text, pos);
            if (rel == std::string_view::npos) break;
            const size_t abs_p = win_lo + rel;
            if (best != std::string::npos && abs_p <= best) break;
            const std::string_view gap = text.substr(abs_p + entry.text.size(), at - (abs_p + entry.text.size()));
            if (valid_header(entry.opener, gap) && !overlaps_any_literal(abs_p, entry.text.size())) {
                best = abs_p;
                break;
            }
            if (rel == 0) break;
            pos = rel - 1;
        }
    }
    return best;
}

template <class Tok>
inline std::vector<uint32_t> encode_prompt_cached_with(
    const Tok & tokenizer, const std::string & text,
    const std::vector<std::pair<size_t, size_t>> * literal_ranges = nullptr) {
    constexpr size_t kMinCachedPromptBytes = 4096;
    constexpr size_t kMaxCachedPromptBytes = size_t(8) << 20;  // 8 MiB (~2-3M tokens)
    constexpr size_t kMaxCacheTotalBytes = size_t(64) << 20;   // 64 MiB total across entries
    constexpr size_t kMaxCacheEntries = 16;
    if (text.size() < kMinCachedPromptBytes || text.size() > kMaxCachedPromptBytes)
        return tokenizer.encode(text, tqllm::Tokenizer::Specials::all, nullptr, literal_ranges);

    constexpr bool kHasGen = requires(const Tok & t) { t.generation(); };
    constexpr bool kHasSafeCut = requires(const Tok & t, const std::string & s) { t.is_safe_cut_special(s); };
    uint64_t gen = 0;
    if constexpr (kHasGen) gen = tokenizer.generation();

    struct ActiveConfig {
        const Tok * tok = nullptr;
        uint64_t gen = 0;
        std::array<uint32_t, kPromptCutTags.size()> tag_ids{};
        std::array<uint8_t, kPromptCutTags.size()> active_idx{};
        size_t n_active = 0;
    };
    struct Cut {
        size_t byte_off = 0;
        size_t tok_off = 0;
        uint8_t tag_idx = 0;
    };
    struct Entry {
        const Tok * tok = nullptr;
        uint64_t gen = 0;
        std::array<uint32_t, kPromptCutTags.size()> tag_ids{};
        std::string text;
        std::vector<std::pair<size_t, size_t>> literal_ranges;
        std::vector<uint32_t> ids;
        std::vector<Cut> cuts;
        size_t bytes = 0;
    };
    static std::mutex mu;
    static std::vector<ActiveConfig> cfg_cache;
    static std::vector<Entry> cache;
    static size_t cache_total_bytes = 0;

    // Resolve active safe cut tags (cached per (tok, gen) when tokenizer provides a per-load generation).
    ActiveConfig cfg{};
    cfg.tok = &tokenizer;
    cfg.gen = gen;
    cfg.tag_ids.fill(~0u);
    bool cfg_hit = false;
    if constexpr (kHasGen) {
        if (gen != 0) {
            std::lock_guard<std::mutex> lk(mu);
            for (const auto & c : cfg_cache) {
                if (c.tok == &tokenizer && c.gen == gen) {
                    cfg = c;
                    cfg_hit = true;
                    break;
                }
            }
        }
    }
    if (!cfg_hit) {
        for (size_t ti = 0; ti < kPromptCutTags.size(); ++ti) {
            const std::string tag_str(kPromptCutTags[ti].text);
            const uint32_t id = tokenizer.special_id(tag_str);
            if (id == ~0u) continue;
            if constexpr (kHasSafeCut) {
                if (!tokenizer.is_safe_cut_special(tag_str)) continue;
            }
            cfg.tag_ids[ti] = id;
        }
        // Exclude any cut tag whose token ID collides with another cut tag.
        for (size_t ti = 0; ti < kPromptCutTags.size(); ++ti) {
            const uint32_t id = cfg.tag_ids[ti];
            if (id == ~0u) continue;
            int count = 0;
            for (uint32_t other : cfg.tag_ids) if (other == id) ++count;
            if (count == 1) cfg.active_idx[cfg.n_active++] = uint8_t(ti);
        }
        if constexpr (kHasGen) {
            if (gen != 0) {
                std::lock_guard<std::mutex> lk(mu);
                cfg_cache.erase(std::remove_if(cfg_cache.begin(), cfg_cache.end(),
                                               [&](const ActiveConfig & c) { return c.tok == &tokenizer; }),
                                cfg_cache.end());
                cfg_cache.insert(cfg_cache.begin(), cfg);
                if (cfg_cache.size() > kMaxCacheEntries) cfg_cache.resize(kMaxCacheEntries);
            }
        }
    }
    if (cfg.n_active == 0) return tokenizer.encode(text, tqllm::Tokenizer::Specials::all, nullptr, literal_ranges);

    // Normalize caller literal_ranges once to match Tokenizer::encode() (0 allocations when already canonical).
    std::vector<std::pair<size_t, size_t>> norm_buf;
    const std::vector<std::pair<size_t, size_t>> * norm_lit = nullptr;
    if (literal_ranges && !literal_ranges->empty()) {
        if (is_canonical_literal_ranges(*literal_ranges, text.size())) {
            norm_lit = literal_ranges;
        } else {
            norm_buf = normalize_literal_ranges(*literal_ranges, text.size());
            if (!norm_buf.empty()) norm_lit = &norm_buf;
        }
    }

    size_t cut_byte = 0, cut_tok = 0;
    std::vector<uint32_t> prefix_ids;
    std::vector<Cut> prefix_cuts;
    {
        std::lock_guard<std::mutex> lk(mu);
        const Entry * best = nullptr;
        size_t best_cut_idx = 0;
        for (const auto & e : cache) {
            if (e.tok != &tokenizer || e.gen != gen || e.tag_ids != cfg.tag_ids || e.cuts.empty()) continue;
            if (e.cuts.back().byte_off <= cut_byte) continue;
            const size_t byte_lcp = size_t(std::mismatch(e.text.begin(), e.text.end(),
                                                         text.begin(), text.end()).first - e.text.begin());
            if (byte_lcp <= cut_byte) continue;
            const size_t valid_lcp = literal_lcp(e.literal_ranges, norm_lit, byte_lcp);
            if (valid_lcp <= cut_byte) continue;
            for (auto it = e.cuts.rbegin(); it != e.cuts.rend(); ++it) {
                const auto [cb, ct, ti] = *it;
                if (cb <= cut_byte) break;
                if (cb + kPromptCutTags[ti].text.size() > valid_lcp) continue;
                cut_byte = cb;
                cut_tok = ct;
                best = &e;
                best_cut_idx = size_t(std::prev(it.base()) - e.cuts.begin());
                break;
            }
        }
        if (best) {
            prefix_ids.assign(best->ids.begin(), best->ids.begin() + std::ptrdiff_t(cut_tok));
            prefix_cuts.assign(best->cuts.begin(), best->cuts.begin() + std::ptrdiff_t(best_cut_idx));
        }
    }

    std::vector<uint32_t> suffix_ids;
    if (cut_byte == 0) {
        suffix_ids = tokenizer.encode(text, tqllm::Tokenizer::Specials::all, nullptr, norm_lit);
    } else if (norm_lit) {
        const auto suf_ranges = suffix_literal_ranges(norm_lit, cut_byte);
        suffix_ids = tokenizer.encode(text.substr(cut_byte), tqllm::Tokenizer::Specials::all, nullptr,
                                      suf_ranges.empty() ? nullptr : &suf_ranges);
    } else {
        suffix_ids = tokenizer.encode(text.substr(cut_byte), tqllm::Tokenizer::Specials::all, nullptr, nullptr);
    }
    std::vector<uint32_t> ids;
    ids.reserve(prefix_ids.size() + suffix_ids.size());
    ids.insert(ids.end(), prefix_ids.begin(), prefix_ids.end());
    ids.insert(ids.end(), suffix_ids.begin(), suffix_ids.end());

    // Single-pass token-order cut collection with per-tag byte cursors (zero sorting, zero nested vectors).
    auto next_non_literal = [&](std::string_view tag, size_t from) -> size_t {
        for (size_t p = from; (p = text.find(tag.data(), p, tag.size())) != std::string::npos; p += tag.size()) {
            if (!in_literal_range(norm_lit, p, tag.size())) return p;
        }
        return std::string::npos;
    };
    std::array<size_t, kPromptCutTags.size()> tag_cur{};
    std::array<bool, kPromptCutTags.size()> tag_ok{};
    std::array<bool, kPromptCutTags.size()> tag_seen{};
    for (size_t ai = 0; ai < cfg.n_active; ++ai) {
        tag_cur[ai] = cut_byte;
        tag_ok[ai] = true;
    }
    std::vector<Cut> suf_cuts;
    bool any_bad = false;
    for (size_t i = 0; i < suffix_ids.size(); ++i) {
        const uint32_t id = suffix_ids[i];
        for (size_t ai = 0; ai < cfg.n_active; ++ai) {
            const uint8_t ti = cfg.active_idx[ai];
            if (cfg.tag_ids[ti] != id) continue;
            tag_seen[ai] = true;
            if (!tag_ok[ai]) break;
            const std::string_view tag = kPromptCutTags[ti].text;
            const size_t p = next_non_literal(tag, tag_cur[ai]);
            if (p == std::string::npos) {
                tag_ok[ai] = false;
                any_bad = true;
            } else {
                suf_cuts.push_back({p, cut_tok + i, ti});
                tag_cur[ai] = p + tag.size();
            }
            break;
        }
    }
    for (size_t ai = 0; ai < cfg.n_active; ++ai) {
        if (!tag_seen[ai] || !tag_ok[ai]) continue;
        const std::string_view tag = kPromptCutTags[cfg.active_idx[ai]].text;
        // Fail closed for this tag if extra non-literal spellings remain (e.g. swallowed by a longer special).
        if (next_non_literal(tag, tag_cur[ai]) != std::string::npos) {
            tag_ok[ai] = false;
            any_bad = true;
        }
    }
    if (any_bad) {
        std::array<bool, kPromptCutTags.size()> ok_by_ti{};
        for (size_t ai = 0; ai < cfg.n_active; ++ai) ok_by_ti[cfg.active_idx[ai]] = tag_ok[ai];
        suf_cuts.erase(std::remove_if(suf_cuts.begin(), suf_cuts.end(),
                                      [&](const Cut & c) { return !ok_by_ti[c.tag_idx]; }),
                       suf_cuts.end());
    }
    // Verify monotonic byte order (guaranteed for left-to-right tokenizers; defensive guard for custom mocks).
    bool ordered = true;
    for (size_t i = 1; i < suf_cuts.size(); ++i) {
        if (suf_cuts[i].byte_off <= suf_cuts[i - 1].byte_off) { ordered = false; break; }
    }
    if (ordered) prefix_cuts.insert(prefix_cuts.end(), suf_cuts.begin(), suf_cuts.end());

    const size_t lit_count = norm_lit ? norm_lit->size() : 0;
    const size_t entry_bytes = text.size() + ids.size() * sizeof(uint32_t) +
                               prefix_cuts.size() * sizeof(Cut) +
                               lit_count * sizeof(std::pair<size_t, size_t>);
    if (!prefix_cuts.empty() && entry_bytes <= kMaxCacheTotalBytes / 2) {
        auto lit_copy = norm_lit ? *norm_lit : std::vector<std::pair<size_t, size_t>>{};
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = cache.begin(); it != cache.end();) {
            const bool stale_tok = (it->tok == &tokenizer) && (it->gen != gen || it->tag_ids != cfg.tag_ids);
            const bool same_prefix = (it->tok == &tokenizer && it->gen == gen && it->tag_ids == cfg.tag_ids &&
                                      it->text.size() <= text.size() &&
                                      std::memcmp(it->text.data(), text.data(), it->text.size()) == 0 &&
                                      literal_lcp(it->literal_ranges, norm_lit, it->text.size()) == it->text.size());
            if (stale_tok || same_prefix) {
                cache_total_bytes -= it->bytes;
                it = cache.erase(it);
            } else {
                ++it;
            }
        }
        while (!cache.empty() && (cache.size() >= kMaxCacheEntries || cache_total_bytes + entry_bytes > kMaxCacheTotalBytes)) {
            cache_total_bytes -= cache.back().bytes;
            cache.pop_back();
        }
        cache_total_bytes += entry_bytes;
        cache.insert(cache.begin(),
                     Entry{&tokenizer, gen, cfg.tag_ids, text, std::move(lit_copy), ids, std::move(prefix_cuts), entry_bytes});
    }
    return ids;
}

inline std::vector<uint32_t> encode_prompt_cached(
    const tqllm::Tokenizer & tokenizer, const std::string & text,
    const std::vector<std::pair<size_t, size_t>> * literal_ranges = nullptr) {
    return encode_prompt_cached_with(tokenizer, text, literal_ranges);
}

}  // namespace tqserve
