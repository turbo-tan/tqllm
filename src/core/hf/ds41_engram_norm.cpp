// Pure-C++ DeepSeek-V4.1 Engram tokenizer compression and hash derivation (Unicode 16.0.0 NFKD+strip_M+lower).
#include "ds41_engram_norm.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace tqllm {
namespace {

#include "ds41_engram_tables.inc"

bool is_deleted(uint32_t cp) {
    const auto * b = std::begin(kDelRanges);
    const auto * e = std::end(kDelRanges);
    const auto * it = std::upper_bound(b, e, cp, [](uint32_t v, const CpRange & r) { return v < r.lo; });
    return it != b && cp <= (it - 1)->hi;
}

bool lookup_single(uint32_t cp, uint32_t & out) {
    const auto * b = std::begin(kSingleRuns);
    const auto * e = std::end(kSingleRuns);
    const auto * it = std::upper_bound(b, e, cp, [](uint32_t v, const SingleRun & r) { return v < r.lo; });
    if (it == b) return false;
    const SingleRun & r = *(it - 1);
    const uint32_t diff = cp - r.lo;
    if (r.kind == 1) {
        if ((diff & 1u) != 0 || diff / 2 >= r.cnt) return false;
        out = uint32_t(int64_t(cp) + r.arg);
        return true;
    }
    if (diff >= r.cnt) return false;
    out = r.kind == 2 ? uint32_t(r.arg) : uint32_t(int64_t(cp) + r.arg);
    return true;
}

const MultiEntry * lookup_multi(uint32_t cp) {
    const auto * b = std::begin(kMultiEntries);
    const auto * e = std::end(kMultiEntries);
    const auto * it = std::lower_bound(b, e, cp, [](const MultiEntry & m, uint32_t v) { return m.cp < v; });
    return (it != e && it->cp == cp) ? it : nullptr;
}

bool is_rust_whitespace(uint32_t cp) {
    if (cp <= 0x20) return cp == 0x20 || (cp >= 0x09 && cp <= 0x0D);
    if (cp < 0x85) return false;
    if (cp == 0x85 || cp == 0xA0 || cp == 0x1680) return true;
    if (cp >= 0x2000 && cp <= 0x200A) return true;
    return cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

void append_utf8(std::string & out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(char(cp));
    } else if (cp < 0x800) {
        out.push_back(char(0xC0 | (cp >> 6)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(char(0xE0 | (cp >> 12)));
        out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(char(0xF0 | (cp >> 18)));
        out.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    }
}

// Strict UTF-8 decoder: decodes one codepoint or returns false on invalid UTF-8.
bool next_utf8(const std::string & s, size_t & i, uint32_t & cp) {
    const uint8_t b0 = uint8_t(s[i]);
    if (b0 < 0x80) { cp = b0; i += 1; return true; }
    if ((b0 & 0xE0) == 0xC0) {
        if (i + 1 >= s.size()) return false;
        const uint8_t b1 = uint8_t(s[i + 1]);
        if ((b1 & 0xC0) != 0x80) return false;
        cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
        if (cp < 0x80) return false;
        i += 2; return true;
    }
    if ((b0 & 0xF0) == 0xE0) {
        if (i + 2 >= s.size()) return false;
        const uint8_t b1 = uint8_t(s[i + 1]), b2 = uint8_t(s[i + 2]);
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) return false;
        cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
        if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
        i += 3; return true;
    }
    if ((b0 & 0xF8) == 0xF0) {
        if (i + 3 >= s.size()) return false;
        const uint8_t b1 = uint8_t(s[i + 1]), b2 = uint8_t(s[i + 2]), b3 = uint8_t(s[i + 3]);
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) return false;
        cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
        if (cp < 0x10000 || cp > 0x10FFFF) return false;
        i += 4; return true;
    }
    return false;
}

// Inverse GPT-2 byte-level BPE unicode mapping (unicode cp -> raw byte, or -1).
int gpt2_byte_of(uint32_t cp) {
    if ((cp >= 33 && cp <= 126) || (cp >= 161 && cp <= 172) || (cp >= 174 && cp <= 255)) return int(cp);
    if (cp < 256 || cp >= 324) return -1;
    // Remapped bytes: 0..32 (33), 127..160 (34), 173 (1) -> 256..323
    const int k = int(cp - 256);
    if (k < 33) return k;
    if (k < 67) return 127 + (k - 33);
    return 173;
}

bool decode_gpt2_piece(const std::string & piece, std::string & bytes_out) {
    bytes_out.clear();
    bytes_out.reserve(piece.size());
    size_t i = 0;
    while (i < piece.size()) {
        uint32_t cp = 0;
        if (!next_utf8(piece, i, cp)) return false;
        const int b = gpt2_byte_of(cp);
        if (b < 0) return false;
        bytes_out.push_back(char(uint8_t(b)));
    }
    return true;
}

std::string normalize_engram_token(const std::string & raw_piece, bool is_added) {
    std::string decoded;
    if (is_added) {
        decoded = raw_piece;
    } else {
        if (!decode_gpt2_piece(raw_piece, decoded)) return raw_piece;
    }
    // Check valid UTF-8 and run per-codepoint NFKD + strip_M + lower.
    std::vector<uint32_t> cps;
    cps.reserve(decoded.size());
    size_t i = 0;
    while (i < decoded.size()) {
        uint32_t cp = 0;
        if (!next_utf8(decoded, i, cp)) return raw_piece;  // invalid UTF-8 (would produce U+FFFD)
        if (cp == 0xFFFD) return raw_piece;
        if (cp >= 0x41 && cp <= 0x5A) {
            cps.push_back(cp + 32);
        } else if (cp >= 0xAC00 && cp <= 0xD7A3) {
            const uint32_t s = cp - 0xAC00;
            cps.push_back(0x1100 + s / 588);
            cps.push_back(0x1161 + (s % 588) / 28);
            if (const uint32_t t = s % 28) cps.push_back(0x11A7 + t);
        } else if (is_deleted(cp)) {
            // stripped
        } else if (uint32_t mapped = 0; lookup_single(cp, mapped)) {
            cps.push_back(mapped);
        } else if (const MultiEntry * me = lookup_multi(cp)) {
            for (uint8_t k = 0; k < me->len; ++k) cps.push_back(kMultiPool[me->off + k]);
        } else {
            cps.push_back(cp);
        }
    }
    // Replace([ \t\r\n]+, " ") in place on `cps`.
    size_t out_n = 0;
    bool in_ws = false;
    for (uint32_t cp : cps) {
        if (cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n') {
            if (!in_ws) { cps[out_n++] = ' '; in_ws = true; }
        } else {
            cps[out_n++] = cp;
            in_ws = false;
        }
    }
    cps.resize(out_n);
    // If the whole normalized string is a single space " ", sentinel preserves it as " ".
    if (cps.size() == 1 && cps[0] == ' ') return " ";
    // Strip leading & trailing Rust White_Space.
    size_t lo = 0, hi = cps.size();
    while (lo < hi && is_rust_whitespace(cps[lo])) ++lo;
    while (hi > lo && is_rust_whitespace(cps[hi - 1])) --hi;
    if (lo == hi) return raw_piece;
    std::string out;
    out.reserve((hi - lo) * 2);
    for (size_t k = lo; k < hi; ++k) append_utf8(out, cps[k]);
    return out;
}

bool is_prime_u64(uint64_t n) {
    if (n < 2) return false;
    if (n == 2 || n == 3) return true;
    if ((n & 1u) == 0 || n % 3 == 0) return false;
    for (uint64_t d = 5; d <= n / d; d += 6)
        if (n % d == 0 || n % (d + 2) == 0) return false;
    return true;
}

// Portable 128-bit unsigned arithmetic (ISO C++ / MSVC safe, zero __int128).
struct U128 {
    uint64_t hi = 0;
    uint64_t lo = 0;
};

U128 u128_add(U128 a, U128 b) {
    const uint64_t lo = a.lo + b.lo;
    return {a.hi + b.hi + (lo < a.lo ? 1ULL : 0ULL), lo};
}

U128 u64_mul128(uint64_t a, uint64_t b) {
    const uint64_t a0 = uint32_t(a), a1 = a >> 32;
    const uint64_t b0 = uint32_t(b), b1 = b >> 32;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + uint32_t(p01) + uint32_t(p10);
    const uint64_t lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    const uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return {hi, lo};
}

U128 u128_mul(U128 a, U128 b) {
    const U128 p = u64_mul128(a.lo, b.lo);
    return {p.hi + a.hi * b.lo + a.lo * b.hi, p.lo};
}

// NumPy SeedSequence (single uint64 seed) -> PCG64 (XSL RR 128/64) -> Lemire bounded uint64.
struct Pcg64 {
    U128 state{};
    U128 inc{};
    static constexpr U128 kMult{2549297995355413924ULL, 4865540595714422341ULL};

    void step() { state = u128_add(u128_mul(state, kMult), inc); }
    uint64_t next_u64() {
        step();
        const uint64_t x = state.hi ^ state.lo;
        const unsigned r = unsigned(state.hi >> 58);
        return r ? ((x >> r) | (x << (64u - r))) : x;
    }
};

uint64_t pcg64_bounded_excl(Pcg64 & g, uint64_t upper) {
    // Matches NumPy PCG64 integers(0, upper): Lemire rejection in [0, upper - 1].
    if (upper <= 1) return 0;
    const uint64_t rng = upper - 1;
    U128 m = u64_mul128(g.next_u64(), upper);
    if (m.lo <= rng) {
        const uint64_t t = (0ULL - upper) % upper;
        while (m.lo < t) m = u64_mul128(g.next_u64(), upper);
    }
    return m.hi;
}

Pcg64 seed_pcg64_u64(uint64_t seed) {
    uint32_t pool[4] = {0, 0, 0, 0};
    uint32_t hash_const = 0x43b0d7e5u;
    auto hashmix = [&](uint32_t v) {
        v ^= hash_const;
        hash_const *= 0x931e8875u;
        v *= hash_const;
        v ^= v >> 16;
        return v;
    };
    auto mix = [](uint32_t x, uint32_t y) {
        uint32_t res = 0xca01f9ddu * x - 0x4973f715u * y;
        res ^= res >> 16;
        return res;
    };
    uint32_t ent[2] = {uint32_t(seed & 0xFFFFFFFFu), uint32_t(seed >> 32)};
    const size_t n_ent = (seed >> 32) ? 2u : 1u;
    for (size_t i = 0; i < 4; ++i) pool[i] = hashmix(i < n_ent ? ent[i] : 0u);
    for (size_t i = 0; i < 4; ++i)
        for (size_t j = 0; j < 4; ++j)
            if (i != j) pool[j] = mix(pool[j], hashmix(pool[i]));

    uint32_t out[8];
    uint32_t state_const = 0x8b51f9ddu;
    for (size_t i = 0; i < 8; ++i) {
        uint32_t v = pool[i % 4] ^ state_const;
        state_const *= 0x58f38dedu;
        v *= state_const;
        v ^= v >> 16;
        out[i] = v;
    }
    auto u128 = [&](int idx) -> U128 {
        const uint64_t hi = uint64_t(out[idx]) | (uint64_t(out[idx + 1]) << 32);
        const uint64_t lo = uint64_t(out[idx + 2]) | (uint64_t(out[idx + 3]) << 32);
        return {hi, lo};
    };
    Pcg64 g;
    const U128 init_state = u128(0);
    const U128 init_seq = u128(4);
    g.inc = {(init_seq.hi << 1) | (init_seq.lo >> 63), (init_seq.lo << 1) | 1ULL};
    g.state = {0, 0};
    g.step();
    g.state = u128_add(g.state, init_state);
    g.step();
    return g;
}

}  // namespace

std::vector<int32_t> ds41_build_engram_token_map(const std::vector<std::string> & tokens,
                                                 const std::vector<uint8_t> & is_added,
                                                 int32_t & unique_out) {
    std::unordered_map<std::string, int32_t> seen;
    seen.reserve(tokens.size());
    std::vector<int32_t> map(tokens.size(), 0);
    int32_t next_id = 0;
    for (size_t i = 0; i < tokens.size(); ++i) {
        const std::string norm = normalize_engram_token(tokens[i], i < is_added.size() && is_added[i] != 0);
        auto [it, inserted] = seen.emplace(norm, next_id);
        if (inserted) ++next_id;
        map[i] = it->second;
    }
    unique_out = next_id;
    return map;
}

std::vector<uint64_t> ds41_engram_head_primes(uint64_t base_vocab, size_t count) {
    if (base_vocab == 0) throw std::invalid_argument("ds41_engram_head_primes: base_vocab must be positive");
    std::vector<uint64_t> out;
    out.reserve(count);
    if (count == 0) return out;
    if (base_vocab == std::numeric_limits<uint64_t>::max())
        throw std::overflow_error("ds41_engram_head_primes: base_vocab overflow");
    uint64_t cand = base_vocab + 1;
    if (cand == 2) {
        out.push_back(2);
        cand = 3;
    } else if ((cand & 1u) == 0) {
        if (cand == std::numeric_limits<uint64_t>::max())
            throw std::overflow_error("ds41_engram_head_primes: prime search overflow");
        ++cand;
    }
    while (out.size() < count) {
        if (is_prime_u64(cand)) out.push_back(cand);
        if (out.size() == count) break;
        if (cand > std::numeric_limits<uint64_t>::max() - 2)
            throw std::overflow_error("ds41_engram_head_primes: prime search overflow");
        cand += 2;
    }
    return out;
}

std::vector<uint64_t> ds41_engram_layer_multipliers(int layer_id, int max_ngram_size, int64_t compressed_vocab_size) {
    if (layer_id < 0 || max_ngram_size <= 0 || compressed_vocab_size <= 0)
        throw std::invalid_argument("ds41_engram_layer_multipliers: invalid arguments");
    constexpr uint64_t kPrime1 = 10007ULL;
    const uint64_t half_bound = uint64_t((std::numeric_limits<int64_t>::max() / compressed_vocab_size) / 2);
    Pcg64 rng = seed_pcg64_u64(kPrime1 * uint64_t(layer_id));
    std::vector<uint64_t> out(static_cast<size_t>(max_ngram_size));
    for (int i = 0; i < max_ngram_size; ++i) {
        out[size_t(i)] = pcg64_bounded_excl(rng, half_bound) * 2ULL + 1ULL;
    }
    return out;
}

}  // namespace tqllm
