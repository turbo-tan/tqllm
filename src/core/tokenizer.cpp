#include <cstdio>
#include "tqllm/tokenizer.hpp"

#include <thread>
#include "fitq_file.hpp"
#include "gguf.hpp"
#include "hf_folder.hpp"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <queue>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

namespace tqllm {
namespace {
template<class T> T read(std::istream & in) { T x{}; in.read(reinterpret_cast<char *>(&x), sizeof(x)); if (!in) throw std::runtime_error("truncated tokenizer data"); return x; }
// Counts, lengths and ids come from the file: checked before anything of that size is allocated.
void fits(std::istream & in, uint64_t bytes) {
    const auto at = in.tellg(); in.seekg(0, std::ios::end); const auto end = in.tellg(); in.seekg(at);
    if (end < at || bytes > uint64_t(end - at)) throw std::runtime_error("truncated tokenizer data");
}
uint32_t read_token_id(std::istream & in) {
    const auto id = read<uint32_t>(in);
    if (id >= (1u << 21)) throw std::runtime_error("tokenizer file: token id " + std::to_string(id) + " is out of range");
    return id;
}
// A token id of GGUF metadata (kept as a double); anything that is no id means "none".
uint32_t metadata_id(double v) { return v >= 0 && v < 4294967295.0 ? uint32_t(v) : UINT32_MAX; }
std::string read_string(std::istream & in, uint32_t n) { if (n > 65536) fits(in, n); std::string s(n, '\0'); in.read(s.data(), n); if (!in) throw std::runtime_error("truncated tokenizer string"); return s; }
std::string read_u16_string(std::istream & in) { return read_string(in, read<uint16_t>(in)); }
void append_utf8(std::string & out, uint32_t cp) {
    if (cp <= 0x7f) out.push_back(char(cp));
    else if (cp <= 0x7ff) { out.push_back(char(0xc0 | (cp >> 6))); out.push_back(char(0x80 | (cp & 63))); }
    else if (cp <= 0xffff) { out.push_back(char(0xe0 | (cp >> 12))); out.push_back(char(0x80 | ((cp >> 6) & 63))); out.push_back(char(0x80 | (cp & 63))); }
    else { out.push_back(char(0xf0 | (cp >> 18))); out.push_back(char(0x80 | ((cp >> 12) & 63))); out.push_back(char(0x80 | ((cp >> 6) & 63))); out.push_back(char(0x80 | (cp & 63))); }
}
struct Rune { uint32_t cp; size_t begin, end; };
std::vector<Rune> runes(const std::string & s) {
    std::vector<Rune> out;
    for (size_t i = 0; i < s.size();) {
        const size_t b = i; const uint8_t c = uint8_t(s[i++]); uint32_t cp;
        if (c < 0x80) cp = c;
        else if ((c & 0xe0) == 0xc0 && i < s.size()) cp = ((c & 31) << 6) | (uint8_t(s[i++]) & 63);
        else if ((c & 0xf0) == 0xe0 && i + 1 < s.size()) { const auto c1=uint8_t(s[i++]),c2=uint8_t(s[i++]); cp=((c&15)<<12)|((c1&63)<<6)|(c2&63); }
        else if ((c & 0xf8) == 0xf0 && i + 2 < s.size()) { const auto c1=uint8_t(s[i++]),c2=uint8_t(s[i++]),c3=uint8_t(s[i++]); cp=((c&7)<<18)|((c1&63)<<12)|((c2&63)<<6)|(c3&63); }
        else cp = 0xfffd;
        out.push_back({cp, b, i});
    }
    return out;
}
uint32_t byte_to_code(uint8_t b) {
    if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174) return b;
    uint32_t n = 0;
    for (int x = 0; x < 256; ++x) if ((x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255)) continue; else { if (x == b) return 256 + n; ++n; }
    return b;
}
int code_to_byte(uint32_t cp) {
    if ((cp >= 33 && cp <= 126) || (cp >= 161 && cp <= 172) || (cp >= 174 && cp <= 255)) return int(cp);
    if (cp < 256 || cp >= 512) return -1;
    int n = int(cp - 256);
    for (int x = 0; x < 256; ++x) if ((x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255)) continue; else { if (n-- == 0) return x; }
    return -1;
}
}

struct Tokenizer::SpecialTrie {
    struct Edge {
        uint8_t ch;
        int32_t next;
    };
    struct Node {
        uint32_t id = UINT32_MAX;
        bool user_defined = false;
        uint32_t child_begin = 0;
        uint32_t child_end = 0;
    };
    std::array<int32_t, 256> root{};
    std::vector<Node> nodes;
    std::vector<Edge> edges;
    bool has_user_defined = false;
    SpecialTrie() { root.fill(-1); }

    static std::shared_ptr<const SpecialTrie> build(
        const std::unordered_map<std::string, uint32_t> & specials,
        const std::unordered_set<std::string> & user_defined) {
        if (specials.empty()) return {};
        struct BuildNode {
            uint32_t id = UINT32_MAX;
            bool user_defined = false;
            std::vector<Edge> kids;
        };
        std::vector<BuildNode> nodes_b(1);
        bool any_user = false;
        for (const auto & [sp, id] : specials) {
            if (sp.empty()) continue;
            size_t cur = 0;
            for (unsigned char ch : sp) {
                int32_t next = -1;
                for (const auto & e : nodes_b[cur].kids) {
                    if (e.ch == ch) { next = e.next; break; }
                }
                if (next < 0) {
                    if (nodes_b.size() >= size_t(INT32_MAX))
                        throw std::runtime_error("tokenizer: special-token trie exceeds index limit");
                    next = int32_t(nodes_b.size());
                    nodes_b[cur].kids.push_back({ch, next});
                    nodes_b.emplace_back();
                }
                cur = size_t(next);
            }
            nodes_b[cur].id = id;
            const bool is_user = user_defined.count(sp) != 0;
            nodes_b[cur].user_defined = is_user;
            any_user = any_user || is_user;
        }
        if (nodes_b.size() == 1) return {};
        auto trie = std::make_shared<SpecialTrie>();
        trie->has_user_defined = any_user;
        for (const auto & e : nodes_b[0].kids) trie->root[e.ch] = e.next;
        trie->nodes.resize(nodes_b.size());
        trie->edges.reserve(nodes_b.size());
        // Root transitions dispatch via root[ch], so node 0 needs no edge list.
        for (size_t u = 1; u < nodes_b.size(); ++u) {
            auto & kids = nodes_b[u].kids;
            std::sort(kids.begin(), kids.end(),
                      [](const Edge & a, const Edge & b) { return a.ch < b.ch; });
            trie->nodes[u].id = nodes_b[u].id;
            trie->nodes[u].user_defined = nodes_b[u].user_defined;
            trie->nodes[u].child_begin = uint32_t(trie->edges.size());
            trie->edges.insert(trie->edges.end(), kids.begin(), kids.end());
            trie->nodes[u].child_end = uint32_t(trie->edges.size());
        }
        return trie;
    }

    // Leftmost + longest-match scan over non-literal segments (O(|text| * L_max), linear for bounded specials).
    bool find_next(bool user_only, std::string_view text, size_t cursor,
                   const std::vector<std::pair<size_t, size_t>> & norm_lit, size_t & lit_idx,
                   size_t & pos, size_t & end, uint32_t & found_id) const {
        if (user_only && !has_user_defined) return false;
        size_t seg_start = cursor;
        size_t li = lit_idx;
        while (seg_start < text.size()) {
            while (li < norm_lit.size() && norm_lit[li].second <= seg_start) ++li;
            if (li < norm_lit.size() && norm_lit[li].first <= seg_start) {
                seg_start = norm_lit[li].second;
                continue;
            }
            const size_t raw_end = (li < norm_lit.size()) ? norm_lit[li].first : text.size();
            for (size_t i = seg_start; i < raw_end; ++i) {
                int32_t node = root[static_cast<uint8_t>(text[i])];
                if (node < 0) continue;
                uint32_t best_id = UINT32_MAX;
                size_t best_end = 0;
                size_t j = i + 1;
                for (;;) {
                    const auto & nd = nodes[size_t(node)];
                    if (nd.id != UINT32_MAX && (!user_only || nd.user_defined)) {
                        best_id = nd.id;
                        best_end = j;
                    }
                    if (j >= raw_end) break;
                    const uint8_t ch = static_cast<uint8_t>(text[j]);
                    int32_t next = -1;
                    for (uint32_t e = nd.child_begin; e < nd.child_end; ++e) {
                        if (edges[e].ch == ch) { next = edges[e].next; break; }
                        if (edges[e].ch > ch) break;
                    }
                    if (next < 0) break;
                    node = next;
                    ++j;
                }
                if (best_id != UINT32_MAX) {
                    lit_idx = li;
                    pos = i;
                    end = best_end;
                    found_id = best_id;
                    return true;
                }
            }
            if (li >= norm_lit.size()) break;
            seg_start = norm_lit[li].second;
        }
        lit_idx = li;
        return false;
    }
};

uint64_t Tokenizer::next_generation() {
    static std::atomic<uint64_t> counter{1};
    return counter.fetch_add(1, std::memory_order_relaxed);
}

bool Tokenizer::is_safe_cut_special(const std::string & tag) const {
    if (tag.empty()) return false;
    const auto it = special_to_id_.find(tag);
    if (it == special_to_id_.end()) return false;
    const uint32_t id = it->second;
    if (id < id_to_piece_.size() && !id_to_piece_[id].empty()) return false;
    for (const auto & [sp, sid] : special_to_id_) {
        if (sp == tag) continue;
        if (sid == id) return false;
        if (sp.find(tag) != std::string::npos) return false;
    }
    return true;
}

void Tokenizer::load(const std::string & path) {
    generation_ = next_generation();
    cache_ = std::make_shared<PieceCache>();
    grammar_vocab_ = std::make_shared<GrammarVocab>();
    if (fitq::is_fitq_source(path) || hf_folder(path)) { load_gguf(path); return; }  // gguf_open() presents tokenizer.json as GGUF keys
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open tokenizer: " + path);
    char magic[8]; in.read(magic, 8);
    if (in.gcount() >= 4 && std::string(magic, 4) == "GGUF") { in.close(); load_gguf(path); return; }
    if (!in || std::string(magic, 8) != "TQTOK001") throw std::runtime_error("invalid tokenizer file");
    const auto nv = read<uint32_t>(in), nm = read<uint32_t>(in), ns = read<uint32_t>(in);
    eos_id_ = read<uint32_t>(in);
    if (eos_id_ >= (1u << 21) && eos_id_ != UINT32_MAX) throw std::runtime_error("tokenizer file: end token id " + std::to_string(eos_id_) + " is out of range");  // UINT32_MAX: none
    id_to_piece_.clear(); piece_to_id_.clear(); special_to_id_.clear();
    special_trie_.reset(); merges_.clear(); merge_rank_.clear();
    id_to_piece_.resize(300000);
    for (uint32_t i = 0; i < nv; ++i) { auto id=read_token_id(in); auto s=read_u16_string(in); if (id>=id_to_piece_.size()) id_to_piece_.resize(id+1); id_to_piece_[id]=s; piece_to_id_.emplace(std::move(s),id); }
    fits(in, uint64_t(nm) * 4); merges_.reserve(nm);
    for (uint32_t i = 0; i < nm; ++i) { auto a=read_u16_string(in), b=read_u16_string(in); const auto rank=static_cast<uint32_t>(i); merge_rank_.emplace(a+char(0)+b,rank); merges_.emplace_back(std::move(a),std::move(b)); }
    for (uint32_t i = 0; i < ns; ++i) { auto id=read_token_id(in); auto s=read_u16_string(in); if (!s.empty()) special_to_id_.emplace(std::move(s),id); }  // an empty special would match everywhere and stop encode() advancing
    const auto nr=read<uint32_t>(in); unicode_ranges_.clear(); fits(in, uint64_t(nr) * 9); unicode_ranges_.reserve(nr);
    for (uint32_t i=0;i<nr;++i) { const auto a=read<uint32_t>(in); const auto b=read<uint32_t>(in); const auto m=read<uint8_t>(in); unicode_ranges_.emplace_back(a,b,m); }
    const auto regex_len=read<uint32_t>(in); marks_in_letters_=read_string(in,regex_len).find("\\p{M}")!=std::string::npos;
    o200k_ = false; tekken_ = false; tekken_num3_ = false; digits3_ = false; spm_ = false; spm_bpe_ = false; deepseek3_ = false; ignore_merges_ = false; tiktoken_ranks_ = false;
    special_trie_ = SpecialTrie::build(special_to_id_, {});
}

void Tokenizer::load_gguf(const std::string & path) {
    static const std::tuple<uint32_t, uint32_t, uint8_t> ranges[] = {
#include "unicode_ranges.inc"
    };
    const auto g = gguf_open(path, GgufDialect::Metadata);  // key/values only: RCO type-42 tensors are not read (#225)
    auto key = [&](const char * k) -> const GgufValue & {
        const auto it = g.kv.find(k);
        if (it == g.kv.end()) throw std::runtime_error(std::string("GGUF has no ") + k + ": " + path);
        return it->second;
    };
    const auto & model_name = key("tokenizer.ggml.model").str;
    const bool is_gemma4 = (model_name == "gemma4");
    const std::string pre = is_gemma4 ? std::string("gemma4") : key("tokenizer.ggml.pre").str;
    const bool known_pre = pre == "qwen2" || pre == "qwen35" || pre == "qwen4" || pre == "minimax-m3" ||
                           pre == "inkling2" || pre == "glm4" || pre == "nanbeige" || pre == "pixtral" ||
                           pre == "tekken" || pre == "tekken-num3" || pre == "llama4" || pre == "deepseek3" ||
                           pre == "deepseek-v3" || pre == "joyai-llm";
    if (!is_gemma4 && (model_name != "gpt2" || !known_pre))
        throw std::runtime_error("GGUF tokenizer differs from the implemented byte-level / Nanbeige / Gemma4 BPE (model " + model_name + ", pre " + pre + "); pass --tokenizer");
    const auto & tokens = key("tokenizer.ggml.tokens").strs;
    const auto & types = key("tokenizer.ggml.token_type").arr;
    const bool is_tekken_pre = pre == "pixtral" || pre == "tekken" || pre == "tekken-num3";
    const auto merges_it = g.kv.find("tokenizer.ggml.merges");
    const bool has_merges = merges_it != g.kv.end() && !merges_it->second.strs.empty();
    const bool use_tiktoken_ranks = g.num("tqllm.tokenizer.tiktoken_ranks", 0) != 0 || (is_tekken_pre && !has_merges);
    static const std::vector<std::string> kEmptyMerges;
    const auto & merges = (use_tiktoken_ranks && merges_it == g.kv.end()) ? kEmptyMerges : key("tokenizer.ggml.merges").strs;
    if (tokens.empty() || types.size() != tokens.size()) throw std::runtime_error("GGUF tokenizer tokens/types mismatch: " + path);
    id_to_piece_.clear(); piece_to_id_.clear(); special_to_id_.clear();
    special_trie_.reset(); merges_.clear(); merge_rank_.clear();
    id_to_piece_.resize(std::max<size_t>(300000, tokens.size()));
    std::unordered_set<std::string> user_specials;
    // token_type: 1 normal, 3 control, 4 user-defined (both matched atomically, as HF added tokens), 5 unused padding
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int t = types[i] >= 0 && types[i] <= 6 ? int(types[i]) : 0;
        if (t == 1 || (is_gemma4 && t == 6)) { id_to_piece_[i] = tokens[i]; piece_to_id_.emplace(tokens[i], uint32_t(i)); }
        else if ((t == 3 || t == 4) && !tokens[i].empty()) special_to_id_.emplace(tokens[i], uint32_t(i));  // an empty one would match everywhere
        if (t == 4 && !tokens[i].empty()) user_specials.insert(tokens[i]);
    }
    merges_.reserve(merges.size());
    for (size_t i = 0; i < merges.size(); ++i) {
        const auto sp = merges[i].find(' ');
        if (sp == std::string::npos) throw std::runtime_error("bad GGUF merge entry: " + merges[i]);
        auto a = merges[i].substr(0, sp), b = merges[i].substr(sp + 1);
        merge_rank_.emplace(a + char(0) + b, uint32_t(i)); merges_.emplace_back(std::move(a), std::move(b));
    }
    eot_id_ = eom_id_ = bos_id_ = UINT32_MAX;
    add_bos_ = false;
    eos_id_ = metadata_id(g.num("tokenizer.ggml.eos_token_id"));
    if (g.has("tokenizer.ggml.eot_token_id")) eot_id_ = metadata_id(g.num("tokenizer.ggml.eot_token_id"));
    else if (is_gemma4) { const auto it = special_to_id_.find("<turn|>"); if (it != special_to_id_.end()) eot_id_ = it->second; }
    if (g.has("tokenizer.ggml.eom_token_id")) eom_id_ = metadata_id(g.num("tokenizer.ggml.eom_token_id"));
    if (g.has("tokenizer.ggml.bos_token_id")) bos_id_ = metadata_id(g.num("tokenizer.ggml.bos_token_id"));
    if (g.has("tokenizer.ggml.add_bos_token")) add_bos_ = g.num("tokenizer.ggml.add_bos_token") != 0;
    else if (is_tekken_pre) add_bos_ = true;
    unicode_ranges_.assign(std::begin(ranges), std::end(ranges));
    marks_in_letters_ = pre == "qwen35" || pre == "qwen4";  // Qwen4: Qwen3.5's split + ignore_merges (llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35)
    tiktoken_ranks_ = use_tiktoken_ranks;
    ignore_merges_ = pre == "qwen4" || is_tekken_pre || tiktoken_ranks_;
    spm_ = pre == "nanbeige";
    spm_bpe_ = is_gemma4;
    tekken_ = is_tekken_pre;
    tekken_num3_ = pre == "tekken-num3";
    if (!tekken_num3_ && pre == "tekken") {
        // Maya-L GGUFs record pre="tekken" alongside arch="nemochonk" and/or nemochonk.tekken_config_json.
        const auto ait = g.kv.find("general.architecture");
        const std::string arch = (ait != g.kv.end()) ? ait->second.str : std::string();
        const auto it = g.kv.find("nemochonk.tekken_config_json");
        if (arch == "nemochonk" ||
            (it != g.kv.end() &&
             (it->second.str.find("\\p{N}{1,3}(?=(?:\\p{N}{3})*") != std::string::npos ||
              it->second.str.find("\\\\p{N}{1,3}(?=(?:\\\\p{N}{3})*") != std::string::npos))) {
            tekken_num3_ = true;
        }
    }
    o200k_ = pre == "minimax-m3" || pre == "inkling2" || pre == "llama4" || tekken_;  // Inkling-2's tokenizer.json Split regex is the same (Isolated, ByteLevel without its own)
    digits3_ = pre == "glm4";
    deepseek3_ = pre == "deepseek3" || pre == "deepseek-v3" || pre == "joyai-llm";
    static const std::tuple<uint32_t, uint32_t, uint8_t> cases[] = {
#include "unicode_case_ranges.inc"
    };
    case_ranges_.assign(std::begin(cases), std::end(cases));
    special_trie_ = SpecialTrie::build(special_to_id_, user_specials);
}

uint8_t Tokenizer::letter_case(uint32_t cp) const {
    auto it=std::upper_bound(case_ranges_.begin(),case_ranges_.end(),cp,[](uint32_t x,const auto & r){return x<std::get<0>(r);});
    if (it==case_ranges_.begin()) return 0;
    --it; return cp<=std::get<1>(*it)?std::get<2>(*it):0;
}

// The MiniMax-M3 split (tokenizer.json, Split invert / ByteLevel without its own regex), alternatives in regex order:
//   A [^\r\n\p{L}\p{N}]?[Lu Lt Lm Lo M]*[Ll Lm Lo M]+('s|'t|'re|'ve|'m|'ll|'d)?   (contractions case-insensitive)
//   B [^\r\n\p{L}\p{N}]?[Lu Lt Lm Lo M]+[Ll Lm Lo M]*('s|...)?
//   C \p{N}{1,3}    D  ?[^\s\p{L}\p{N}]+[\r\n/]*    E \s*[\r\n]+    F \s+(?!\S)    G \s+
// with the regex engine's greedy-then-backtrack choices made explicitly.
std::vector<std::string> Tokenizer::pretokenize_o200k(const std::string & text) const {
    std::vector<std::string> out; const auto rs=runes(text); const size_t n=rs.size();
    auto cat=[&](size_t p){return p<n?category(rs[p].cp):uint8_t(0);};
    auto letter=[&](size_t p){return p<n&&(cat(p)&1);};
    auto mark=[&](size_t p){return p<n&&(cat(p)&2);};
    auto num=[&](size_t p){return p<n&&(cat(p)&4);};
    auto space=[&](size_t p){return p<n&&(cat(p)&8);};
    auto nl=[&](size_t p){return p<n&&(rs[p].cp=='\r'||rs[p].cp=='\n');};
    auto up=[&](size_t p){ if(p>=n) return false; if(mark(p)) return true; if(!letter(p)) return false; return (letter_case(rs[p].cp)&32)==0; };  // Lu Lt Lm Lo M
    auto lo=[&](size_t p){ if(p>=n) return false; if(mark(p)) return true; if(!letter(p)) return false; return (letter_case(rs[p].cp)&16)==0; };  // Ll Lm Lo M
    auto prefix_ok=[&](size_t p){return p<n&&!nl(p)&&!letter(p)&&!num(p);};
    auto contraction=[&](size_t p)->size_t{
        if(tekken_||p>=n||rs[p].cp!='\'') return 0;
        static const char * suffix[]={"s","t","re","ve","m","ll","d"};
        for(const char * x:suffix){size_t m=0;while(x[m])++m; if(p+1+m>n) continue; bool ok=true;
            for(size_t k=0;k<m;++k){uint32_t c=rs[p+1+k].cp; if(c>127||char(std::tolower(int(c)))!=x[k]){ok=false;break;}} if(ok) return 1+m;}
        return 0;
    };
    // A / B from s (s already past any prefix); returns the end or 0 when the alternative does not match here
    auto alt_a=[&](size_t s)->size_t{
        size_t u=0; while(up(s+u))++u;
        for(size_t k=u+1;k-->0;){ size_t l=0; while(lo(s+k+l))++l; if(l){ size_t e=s+k+l; return e+contraction(e);} }
        return 0;
    };
    auto alt_b=[&](size_t s)->size_t{
        size_t u=0; while(up(s+u))++u;
        if(!u) return 0;
        size_t e=s+u; while(lo(e))++e;
        return e+contraction(e);
    };
    size_t i=0;
    while(i<n) {
        size_t j=0;
        for(int alt=0; alt<2 && !j; ++alt){  // A then B, each with the optional prefix tried first
            auto f=[&](size_t s){return alt==0?alt_a(s):alt_b(s);};
            if(prefix_ok(i)) j=f(i+1);
            if(!j) j=f(i);
        }
        if (!j && num(i)) {
            if (tekken_num3_) {
                size_t end = i + 1;
                while (end < n && num(end)) ++end;
                size_t p = i;
                const size_t rem = (end - i) % 3;
                if (rem) {
                    out.push_back(text.substr(rs[p].begin, rs[p + rem - 1].end - rs[p].begin));
                    p += rem;
                }
                for (; p < end; p += 3) {
                    out.push_back(text.substr(rs[p].begin, rs[p + 2].end - rs[p].begin));
                }
                i = end;
                continue;
            }
            j = i + 1;
            if (!tekken_) while (j < n && j < i + 3 && num(j)) ++j;
        }
        if(!j) {
            for(size_t s : {i+1, i}) {
                if(s==i+1 && !(rs[i].cp==' ')) continue;
                if(s<n && !space(s) && !letter(s) && !num(s)) { size_t e=s; while(e<n&&!space(e)&&!letter(e)&&!num(e))++e; while(e<n&&(nl(e)||rs[e].cp=='/'))++e; j=e; break; }
            }
        }
        if(!j && space(i)) {
            size_t w=i; while(space(w))++w;
            size_t last=n; for(size_t p=i;p<w;++p) if(nl(p)) last=p;
            if(last<n) j=last+1;                          // E
            else if(w==n) j=w;                             // F at the end
            else if(w-i>=2) j=w-1;                         // F: the last space goes with the next token
            else j=w;                                      // G
        }
        if(!j) j=i+1;
        out.push_back(text.substr(rs[i].begin, rs[j-1].end-rs[i].begin)); i=j;
    }
    return out;
}

// DeepSeek-V4.1 (`joyai-llm`): Sequence of three Isolated regex splits:
//   1. \p{N}{1,3}
//   2. [\u4E00-\u9FA5\u3040-\u309F\u30A0-\u30FF]+ (CJK / Hiragana / Katakana runs)
//   3. [ascii punct][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ |  ?[\p{P}\p{S}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
uint8_t Tokenizer::category(uint32_t cp) const {
    auto it=std::upper_bound(unicode_ranges_.begin(),unicode_ranges_.end(),cp,[](uint32_t x,const auto & r){return x<std::get<0>(r);});
    if (it==unicode_ranges_.begin()) return 0;
    --it; return cp<=std::get<1>(*it)?std::get<2>(*it):0;
}
bool Tokenizer::is_letter(uint32_t cp) const { const auto c=category(cp); return (c&3)!=0; }

// DeepSeek-V3 / V4 / V4.1 pre-tokenizer (llama.cpp LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM / JOYAI_LLM):
// three sequential Isolated splits over a single UTF-8 decode:
//   1. \p{N}{1,3}
//   2. [\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+
//   3. [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
//      |  ?[\p{P}\p{S}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
std::vector<std::string> Tokenizer::pretokenize_deepseek3(const std::string & text) const {
    const auto rs = runes(text);
    const size_t n = rs.size();
    if (n == 0) return {};

    auto is_ascii_punct = [](uint32_t cp) {
        return (cp >= 0x21 && cp <= 0x2F) || (cp >= 0x3A && cp <= 0x40) ||
               (cp >= 0x5B && cp <= 0x60) || (cp >= 0x7B && cp <= 0x7E);
    };
    auto is_ascii_alpha = [](uint32_t cp) { return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z'); };
    auto is_cjk_kana = [](uint32_t cp) {
        return (cp >= 0x4E00 && cp <= 0x9FA5) || (cp >= 0x3040 && cp <= 0x309F) || (cp >= 0x30A0 && cp <= 0x30FF);
    };
    auto is_num = [&](uint32_t cp) { return (category(cp) & 4) != 0; };

    std::vector<std::string> out;
    auto emit = [&](size_t a, size_t b) {
        if (a < b) out.push_back(text.substr(rs[a].begin, rs[b - 1].end - rs[a].begin));
    };

    // Pass 3: main alternation within one non-digit span [start, end) bounded by pass 1/2 split barriers.
    // Note: pass 2 CJK/Kana spans still run pass 3 inside (e.g. Katakana middle dot U+30FB splits as punctuation).
    auto split_pass3 = [&](size_t start, size_t end) {
        auto cat = [&](size_t p) { return p < end ? category(rs[p].cp) : uint8_t(0); };
        auto letter = [&](size_t p) { return p < end && (cat(p) & 1) != 0; };
        auto let_mark = [&](size_t p) { return p < end && (cat(p) & (1 | 2)) != 0; };
        // Unicode White_Space (\s in Rust/HF regex excludes ASCII FS..US 0x1C..0x1F)
        auto space = [&](size_t p) {
            return p < end && (cat(p) & 8) != 0 && !(rs[p].cp >= 0x1C && rs[p].cp <= 0x1F);
        };
        auto ps = [&](size_t p) { return p < end && (cat(p) & 16) != 0; };
        auto nl = [&](size_t p) { return p < end && (rs[p].cp == '\r' || rs[p].cp == '\n'); };
        size_t i = start, raw = start;
        while (i < end) {
            size_t j = 0;
            if (is_ascii_punct(rs[i].cp) && i + 1 < end && is_ascii_alpha(rs[i + 1].cp)) {
                j = i + 2;
                while (j < end && is_ascii_alpha(rs[j].cp)) ++j;
            }
            if (!j) {
                size_t p = i;
                if (!nl(p) && !letter(p) && !ps(p) && p + 1 < end && let_mark(p + 1)) ++p;
                if (let_mark(p)) { j = p + 1; while (let_mark(j)) ++j; }
            }
            if (!j) {
                size_t p = i;
                if (rs[p].cp == ' ' && p + 1 < end && ps(p + 1)) ++p;
                if (ps(p)) {
                    j = p + 1;
                    while (ps(j)) ++j;
                    while (nl(j)) ++j;
                }
            }
            if (!j && space(i)) {
                size_t w = i; while (space(w)) ++w;
                size_t last = end; for (size_t p = i; p < w; ++p) if (nl(p)) last = p;
                if (last < end) j = last + 1;
                else if (w == end || w - i == 1) j = w;
                else j = w - 1;
            }
            if (j) {
                emit(raw, i);
                emit(i, j);
                i = raw = j;
            } else {
                ++i;
            }
        }
        emit(raw, end);
    };

    // Stream pass 1 (\p{N}{1,3}) and pass 2 (CJK/Kana barriers) directly into emit / split_pass3.
    for (size_t i = 0; i < n; ) {
        if (is_num(rs[i].cp)) {
            size_t j = i + 1;
            while (j < n && j < i + 3 && is_num(rs[j].cp)) ++j;
            emit(i, j);
            i = j;
        } else {
            const bool cjk = is_cjk_kana(rs[i].cp);
            size_t j = i + 1;
            while (j < n && !is_num(rs[j].cp) && is_cjk_kana(rs[j].cp) == cjk) ++j;
            split_pass3(i, j);
            i = j;
        }
    }
    return out;
}

std::vector<std::string> Tokenizer::pretokenize(const std::string & text) const {
    if (spm_bpe_) {
        // Gemma 4 (LLAMA_VOCAB_PRE_TYPE_GEMMA4): split only on newline runs ([^\n]+|[\n]+).
        std::vector<std::string> out;
        size_t i = 0;
        while (i < text.size()) {
            const bool is_nl = (text[i] == '\n');
            size_t j = i + 1;
            while (j < text.size() && (text[j] == '\n') == is_nl) ++j;
            out.push_back(text.substr(i, j - i));
            i = j;
        }
        return out;
    }
    if (o200k_) return pretokenize_o200k(text);
    if (deepseek3_) return pretokenize_deepseek3(text);
    std::vector<std::string> out; const auto rs=runes(text); size_t i=0;
    auto has=[&](size_t p,uint8_t mask){return p<rs.size()&&(category(rs[p].cp)&mask)!=0;};
    const uint8_t let=marks_in_letters_?(1|2):1;  // letter-run class
    auto word=[&](size_t p){return has(p,1|4);};      // excluded from the optional prefix before a letter run
    auto nopunct=[&](size_t p){return has(p,let|4);}; // excluded from punctuation runs
    auto slice=[&](size_t a,size_t b){return text.substr(rs[a].begin,rs[b-1].end-rs[a].begin);};
    while(i<rs.size()) {
        size_t j=i;
        if (rs[i].cp=='\'') {
            static const char * suffix[]={"s","t","re","ve","m","ll","d"};
            for (const char * x:suffix) { size_t n=0; while(x[n])++n; if(i+1+n>rs.size())continue; bool ok=true; for(size_t k=0;k<n;++k){uint32_t c=rs[i+1+k].cp; if(c>127||char(std::tolower(int(c)))!=x[k]){ok=false;break;}} if(ok){j=i+1+n;break;} }
        }
        if(j==i) {
            size_t p=i;
            if(!word(p)&&rs[p].cp!='\r'&&rs[p].cp!='\n'&&p+1<rs.size()&&has(p+1,let))++p;
            if(has(p,let)){j=p+1;while(has(j,let))++j;}
        }
        if(j==i && has(i,4)) { j=i+1; if(digits3_) while(j<i+3&&has(j,4))++j; }  // \p{N} (Qwen) or \p{N}{1,3} (GLM-4 / 5)
        if(j==i) {
            size_t p=i;
            if(rs[p].cp==' '&&p+1<rs.size()&&!has(p+1,8)&&!nopunct(p+1))++p;
            if(p<rs.size()&&!has(p,8)&&!nopunct(p)){j=p+1;while(j<rs.size()&&!has(j,8)&&!nopunct(j))++j;while(j<rs.size()&&(rs[j].cp=='\r'||rs[j].cp=='\n'))++j;}
        }
        if(j==i && has(i,8)) {
            size_t k=i;while(has(k,8))++k;
            size_t last_nl=k;for(size_t p=i;p<k;++p)if(rs[p].cp=='\r'||rs[p].cp=='\n')last_nl=p;
            if(last_nl<k)j=last_nl+1;                  // \s*[\r\n]+ : through the run's last newline
            else if(k==rs.size()||k-i==1)j=k;          // \s+(?!\S) at the end, or a lone \s via \s+
            else j=k-1;                                // \s+(?!\S) : the last space goes with the next token
        }
        if(j==i) j=i+1;
        out.push_back(slice(i,j)); i=j;
    }
    return out;
}

size_t Tokenizer::piece_cache_capacity() const { return std::max<size_t>(size_t(1) << 18, 2 * piece_to_id_.size()); }
size_t Tokenizer::piece_cache_size() const { std::shared_lock<std::shared_mutex> l(cache_->m); return cache_->map.size(); }

std::vector<uint32_t> Tokenizer::encode_piece(const std::string & piece, std::vector<uint32_t> * lens) const {
    constexpr size_t kMaxPiece = 64;
    if (piece.size() > kMaxPiece) return merge_piece(piece, lens);
    {
        std::shared_lock<std::shared_mutex> l(cache_->m);
        if (const auto it = cache_->map.find(piece); it != cache_->map.end()) {
            if (lens) lens->insert(lens->end(), it->second.second.begin(), it->second.second.end());
            return it->second.first;
        }
    }
    std::vector<uint32_t> n;
    auto ids = merge_piece(piece, &n);
    if (lens) lens->insert(lens->end(), n.begin(), n.end());
    const size_t cap = piece_cache_capacity();
    std::unique_lock<std::shared_mutex> l(cache_->m);
    if (cache_->map.size() >= cap)  // drop a quarter (hash order), keep the rest warm
        for (auto it = cache_->map.begin(); it != cache_->map.end() && cache_->map.size() > cap - cap / 4;) it = cache_->map.erase(it);
    cache_->map.emplace(piece, std::make_pair(ids, std::move(n)));
    return ids;
}

// BPE: merge the lowest-ranked adjacent pair, the leftmost among equals, until none is in the merge table. A heap of
// candidate pairs over a linked list of symbols, O(n log n): the rescan of every pair after each merge was quadratic,
// and a request can hold a piece of hundreds of kilobytes with no pre-token break.
std::vector<uint32_t> Tokenizer::merge_piece(const std::string & piece, std::vector<uint32_t> * lens) const {
    struct Sym { std::string s; int prev, next; uint32_t ver; uint32_t orig_bytes; };
    const int n = int(piece.size());
    if (spm_bpe_ && n && piece.find_first_not_of('\n') == std::string::npos) {
        if (const auto it = piece_to_id_.find(piece); it != piece_to_id_.end()) {
            if (lens) lens->push_back(uint32_t(n));
            return {it->second};
        }
    }
    if (!spm_bpe_ && ignore_merges_ && n) {  // the whole pre-token is a piece: no merges (tiktoken / HF ignore_merges)
        std::string whole;
        for (unsigned char ch : piece) append_utf8(whole, byte_to_code(ch));
        if (const auto it = piece_to_id_.find(whole); it != piece_to_id_.end()) {
            if (lens) lens->push_back(uint32_t(n));
            return {it->second};
        }
    }
    std::vector<Sym> sy;
    if (spm_) {  // symbols are the UTF-8 characters of the text itself (no byte-to-unicode map)
        for (size_t i = 0; i < piece.size();) {
            size_t j = i + 1;
            while (j < piece.size() && (static_cast<unsigned char>(piece[j]) & 0xC0) == 0x80) ++j;
            sy.push_back({piece.substr(i, j - i), 0, 0, 0, uint32_t(j - i)}); i = j;
        }
        const int m = int(sy.size());
        for (int i = 0; i < m; ++i) { sy[i].prev = i - 1; sy[i].next = i + 1 < m ? i + 1 : -1; }
    } else if (spm_bpe_) {
        for (size_t i = 0; i < piece.size();) {
            if (piece[i] == ' ') {
                sy.push_back({"\xE2\x96\x81", 0, 0, 0, 1u});
                ++i;
            } else {
                size_t j = i + 1;
                while (j < piece.size() && (static_cast<unsigned char>(piece[j]) & 0xC0) == 0x80) ++j;
                sy.push_back({piece.substr(i, j - i), 0, 0, 0, uint32_t(j - i)});
                i = j;
            }
        }
        for (int i = 0; i < int(sy.size()); ++i) {
            sy[size_t(i)].prev = i - 1;
            sy[size_t(i)].next = (i + 1 < int(sy.size())) ? (i + 1) : -1;
        }
    } else {
        sy.resize(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            append_utf8(sy[i].s, byte_to_code(static_cast<unsigned char>(piece[i])));
            sy[i].prev = i - 1;
            sy[i].next = i + 1 < n ? i + 1 : -1;
            sy[i].ver = 0;
            sy[i].orig_bytes = 1u;
        }
    }
    const int ns = int(sy.size());
    struct Cand { uint32_t rank; int at; uint32_t vl, vr; };
    auto later = [](const Cand & a, const Cand & b) { return a.rank != b.rank ? a.rank > b.rank : a.at > b.at; };
    std::priority_queue<Cand, std::vector<Cand>, decltype(later)> q(later);
    std::string key;
    auto push = [&](int i) {
        const int j = sy[i].next;
        if (j < 0) return;
        if (tiktoken_ranks_) {
            key = sy[i].s; key += sy[j].s;
            if (const auto it = piece_to_id_.find(key); it != piece_to_id_.end()) q.push({it->second, i, sy[i].ver, sy[j].ver});
            return;
        }
        key = sy[i].s; key += char(0); key += sy[j].s;
        if (const auto it = merge_rank_.find(key); it != merge_rank_.end()) q.push({it->second, i, sy[i].ver, sy[j].ver});
    };
    for (int i = 0; i + 1 < ns; ++i) push(i);
    while (!q.empty()) {
        const Cand c = q.top(); q.pop();
        const int i = c.at, j = sy[i].next;
        if (j < 0 || sy[i].ver != c.vl || sy[j].ver != c.vr) continue;  // a symbol of this pair changed since it was queued
        sy[i].s += sy[j].s; sy[i].orig_bytes += sy[j].orig_bytes; ++sy[i].ver;
        sy[i].next = sy[j].next; if (sy[j].next >= 0) sy[sy[j].next].prev = i;
        sy[j].s.clear(); ++sy[j].ver; sy[j].next = -1;
        if (sy[i].prev >= 0) push(sy[i].prev);
        push(i);
    }
    std::vector<uint32_t> ids;
    for (int i = ns ? 0 : -1; i >= 0; i = sy[i].next) {
        const auto & s = sy[i].s;
        const auto it = piece_to_id_.find(s);
        if (it == piece_to_id_.end() && (spm_ || spm_bpe_)) {  // byte fallback: one <0xXX> piece per byte
            for (unsigned char ch : s) {
                char name[8]; std::snprintf(name, sizeof name, "<0x%02X>", ch);
                const auto b = piece_to_id_.find(name);
                if (b == piece_to_id_.end()) throw std::runtime_error(std::string("tokenizer has no byte-fallback piece ") + name);
                ids.push_back(b->second);
                if (lens) lens->push_back(spm_bpe_ ? 1u : 0u);
            }
            if (lens && spm_) { uint32_t m = 0; for (unsigned char ch : s) m += (ch & 0xC0) != 0x80; lens->back() = m; }
            continue;
        }
        if (it == piece_to_id_.end()) throw std::runtime_error("tokenizer has no byte-fallback piece for \"" + s + "\"");
        ids.push_back(it->second);
        if (lens) lens->push_back(sy[i].orig_bytes);
    }
    return ids;
}

// Metaspace (prepend_scheme "first", split false): spaces become U+2581 and the text start gets one; the whole
// segment is one BPE word. A segment after a special token gets no prefix.
std::vector<uint32_t> Tokenizer::encode_spm(const std::string & text, bool at_start) const {
    static const std::string kSp = "\xE2\x96\x81";
    std::string m = at_start && (text.empty() || text[0] != ' ') ? kSp : std::string();  // HF: no prefix when the text already starts with one
    for (char c : text) { if (c == ' ') m += kSp; else m.push_back(c); }
    return encode_piece(m);
}

std::vector<uint32_t> Tokenizer::encode(const std::string & text) const {
    return encode(text, Specials::all, nullptr, nullptr);
}
std::vector<uint32_t> Tokenizer::encode(const std::string & text, Specials specials,
                                       std::vector<std::pair<uint32_t, uint32_t>> * offsets,
                                       const std::vector<std::pair<size_t, size_t>> * literal_ranges) const {
    const bool has_lit = literal_ranges && !literal_ranges->empty();
    std::vector<uint32_t> ids, lens; size_t cursor = 0;
    if (offsets) offsets->clear();
    if (spm_ && offsets) throw std::runtime_error("tokenizer: byte offsets are not supported for the Nanbeige tokenizer");
    std::vector<std::pair<size_t, size_t>> norm_lit;
    if (has_lit && specials != Specials::none) {
        norm_lit.reserve(literal_ranges->size());
        bool sorted = true;
        for (const auto & [b, e] : *literal_ranges) {
            const size_t lo = std::min(b, text.size());
            const size_t hi = std::min(e, text.size());
            if (lo >= hi) continue;
            if (!norm_lit.empty() && lo < norm_lit.back().first) sorted = false;
            norm_lit.emplace_back(lo, hi);
        }
        if (!sorted) std::sort(norm_lit.begin(), norm_lit.end());
        if (norm_lit.size() > 1) {
            size_t w = 0;
            for (size_t r = 1; r < norm_lit.size(); ++r) {
                if (norm_lit[r].first <= norm_lit[w].second)
                    norm_lit[w].second = std::max(norm_lit[w].second, norm_lit[r].second);
                else
                    norm_lit[++w] = norm_lit[r];
            }
            norm_lit.resize(w + 1);
        }
    }
    auto plain = [&](size_t from, size_t to) {
        if (spm_) { auto x = encode_spm(text.substr(from, to - from), from == 0); ids.insert(ids.end(), x.begin(), x.end()); return; }
        size_t at = from;
        for (const auto & part : pretokenize(text.substr(from, to - from))) {
            if (offsets) {
                lens.clear();
                auto x = encode_piece(part, &lens);
                ids.insert(ids.end(), x.begin(), x.end());
                for (auto n : lens) { offsets->emplace_back(uint32_t(at), uint32_t(at + n)); at += n; }
            } else {
                auto x = encode_piece(part);
                ids.insert(ids.end(), x.begin(), x.end());
                at += part.size();
            }
        }
        if (at != to) throw std::runtime_error("tokenizer: pretokenized pieces do not cover the text");
    };
    const SpecialTrie * trie = (specials == Specials::none) ? nullptr : special_trie_.get();
    const bool user_only = (specials == Specials::user_only);
    size_t lit_idx = 0;
    while (cursor < text.size()) {
        size_t pos = std::string::npos, end = 0;
        uint32_t found_id = UINT32_MAX;
        if (!trie || !trie->find_next(user_only, text, cursor, norm_lit, lit_idx, pos, end, found_id)) {
            plain(cursor, text.size());
            break;
        }
        if (pos > cursor) plain(cursor, pos);
        ids.push_back(found_id);
        if (offsets) offsets->emplace_back(uint32_t(pos), uint32_t(end));
        cursor = end;
    }
    return ids;
}
size_t Tokenizer::warm_cache(unsigned threads) const {
    if (spm_bpe_) return 0;
    if (!threads) threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::string> pieces;
    for (const auto & s : id_to_piece_) {
        if (s.empty()) continue;
        std::string raw;
        for (const auto & r : runes(s)) { const int b = code_to_byte(r.cp); if (b < 0) { raw.clear(); break; } raw.push_back(char(b)); }
        if (!raw.empty() && raw.size() <= 64) pieces.push_back(std::move(raw));
    }
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t)
        pool.emplace_back([&, t] { for (size_t i = t; i < pieces.size(); i += threads) encode_piece(pieces[i]); });
    for (auto & th : pool) th.join();
    std::shared_lock<std::shared_mutex> l(cache_->m);
    return cache_->map.size();
}

std::string Tokenizer::decode(const std::vector<uint32_t> & ids) const {
    std::string out;
    for(uint32_t id:ids){if(id>=id_to_piece_.size()||id_to_piece_[id].empty())continue; const auto & s=id_to_piece_[id]; bool special=false;for(const auto & p:special_to_id_)if(p.first==s){special=true;break;} if(special)continue;
        if(spm_ || spm_bpe_){
            if(s.size()==6&&s.compare(0,3,"<0x")==0&&s[5]=='>'){out.push_back(char(std::stoi(s.substr(3,2),nullptr,16)));continue;}
            for(size_t k=0;k<s.size();){if(s.compare(k,3,"\xE2\x96\x81")==0){out.push_back(' ');k+=3;}else out.push_back(s[k++]);}
            continue;
        }
        for(const auto & r:runes(s)){int b=code_to_byte(r.cp);if(b>=0)out.push_back(char(b));}
    }
    return out;
}
}
