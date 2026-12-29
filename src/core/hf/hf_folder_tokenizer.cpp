// Hugging Face tokenizer loaders (tokenizer.json, tiktoken.model, Mistral tekken.json) for HfFolder.
#include "hf_folder.hpp"
#include "hf_arch.hpp"
#include "fitq_file.hpp"

#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tqllm {

namespace {

const Json & need(const Json & o, const std::string & k) {
    const Json * v = o.get(k);
    if (!v) throw std::runtime_error("hf: no '" + k + "'");
    return *v;
}

std::string decode_base64(std::string_view in) {
    if (in.empty() || in.size() % 4 != 0) throw std::runtime_error("hf: invalid base64 in tiktoken.model");
    static constexpr auto kDec = [] {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[size_t(c)] = int8_t(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[size_t(c)] = int8_t(c - 'a' + 26);
        for (int c = '0'; c <= '9'; ++c) t[size_t(c)] = int8_t(c - '0' + 52);
        t[size_t('+')] = 62;
        t[size_t('/')] = 63;
        return t;
    }();
    std::string out;
    out.reserve((in.size() / 4) * 3);
    for (size_t i = 0; i < in.size(); i += 4) {
        const bool last = i + 4 == in.size();
        const char c0 = in[i], c1 = in[i + 1], c2 = in[i + 2], c3 = in[i + 3];
        const int8_t v0 = kDec[uint8_t(c0)], v1 = kDec[uint8_t(c1)];
        if (v0 < 0 || v1 < 0) throw std::runtime_error("hf: invalid base64 in tiktoken.model");
        if (c2 == '=' && c3 == '=') {
            if (!last || (v1 & 0x0f)) throw std::runtime_error("hf: invalid base64 in tiktoken.model");
            out.push_back(char((v0 << 2) | (v1 >> 4)));
            break;
        }
        const int8_t v2 = kDec[uint8_t(c2)];
        if (v2 < 0) throw std::runtime_error("hf: invalid base64 in tiktoken.model");
        if (c3 == '=') {
            if (!last || (v2 & 0x03)) throw std::runtime_error("hf: invalid base64 in tiktoken.model");
            out.push_back(char((v0 << 2) | (v1 >> 4)));
            out.push_back(char(((v1 & 0x0f) << 4) | (v2 >> 2)));
            break;
        }
        const int8_t v3 = kDec[uint8_t(c3)];
        if (v3 < 0) throw std::runtime_error("hf: invalid base64 in tiktoken.model");
        out.push_back(char((v0 << 2) | (v1 >> 4)));
        out.push_back(char(((v1 & 0x0f) << 4) | (v2 >> 2)));
        out.push_back(char(((v2 & 0x03) << 6) | v3));
    }
    return out;
}

std::string bytes_to_gpt2_piece(std::string_view raw) {
    static constexpr auto kCode = [] {
        std::array<uint32_t, 256> m{};
        uint32_t extra = 256;
        for (int b = 0; b < 256; ++b) {
            if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174) m[size_t(b)] = uint32_t(b);
            else m[size_t(b)] = extra++;
        }
        return m;
    }();
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char b : raw) {
        const uint32_t cp = kCode[b];
        if (cp <= 0x7f) out.push_back(char(cp));
        else {
            out.push_back(char(0xc0 | (cp >> 6)));
            out.push_back(char(0x80 | (cp & 63)));
        }
    }
    return out;
}

void parse_tiktoken(const std::string & text, uint64_t vocab, std::vector<std::string> & tokens,
                    std::vector<double> & types) {
    size_t count = 0;
    for (size_t pos = 0; pos < text.size();) {
        size_t end = text.find('\n', pos);
        if (end == std::string::npos) end = text.size();
        std::string_view line(text.data() + pos, end - pos);
        pos = end < text.size() ? end + 1 : end;
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (line.empty()) continue;
        const size_t sp = line.find(' ');
        if (sp == std::string_view::npos || sp == 0 || sp + 1 == line.size() || line.find(' ', sp + 1) != std::string_view::npos)
            throw std::runtime_error("hf: malformed line in tiktoken.model");
        uint64_t rank = 0;
        const auto rstr = line.substr(sp + 1);
        const auto [ptr, ec] = std::from_chars(rstr.data(), rstr.data() + rstr.size(), rank);
        if (ec != std::errc{} || ptr != rstr.data() + rstr.size() || rank >= vocab)
            throw std::runtime_error("hf: invalid token rank in tiktoken.model");
        if (types[rank] == 1) throw std::runtime_error("hf: duplicate token rank in tiktoken.model");
        tokens[rank] = bytes_to_gpt2_piece(decode_base64(line.substr(0, sp)));
        types[rank] = 1;
        ++count;
    }
    if (!count) throw std::runtime_error("hf: empty tiktoken.model");
}

bool post_processor_adds_bos(const Json * pp, const std::string & bos_str) {
    if (!pp || pp->kind != Json::Object || bos_str.empty()) return false;
    const Json * tp = pp->get("type");
    if (!tp || tp->kind != Json::String) return false;
    if (tp->str == "Sequence") {
        const Json * procs = pp->get("processors");
        if (!procs || procs->kind != Json::Array) return false;
        for (const Json & p : procs->arr) {
            if (post_processor_adds_bos(&p, bos_str)) return true;
        }
        return false;
    }
    if (tp->str == "TemplateProcessing") {
        const Json * single = pp->get("single");
        if (!single || single->kind != Json::Array || single->arr.empty()) return false;
        const Json * st = single->arr[0].get("SpecialToken");
        if (!st || st->kind != Json::Object) return false;
        const Json * id = st->get("id");
        return id && id->kind == Json::String && id->str == bos_str;
    }
    return false;
}

}  // namespace

void HfFolder::tokenizer(GgufFile & f, const std::string & pre, uint64_t vocab, const fitq::File * fitq) const {
    if (vocab > (uint64_t(1) << 24)) throw std::runtime_error("hf: invalid vocab_size " + std::to_string(vocab));  // sizes the tables below
    auto read = [&](const char * name) { return hf_read_sidecar(dir_, fitq, name); };
    std::vector<std::string> tokens(vocab);
    std::vector<double> types(vocab, 5);  // unused
    std::vector<std::string> merges;
    bool tiktoken_ranks = false;
    bool pp_adds_bos = false;
    Json c;
    const bool listed_tt = fitq && fitq->source_files().contains("tiktoken.model") &&
                           !fitq->source_files().contains("tokenizer.json");
    if (!listed_tt && (hf_has_sidecar(dir_, fitq, "tokenizer.json") || !hf_has_sidecar(dir_, fitq, "tiktoken.model"))) {
        const std::string tj = read("tokenizer.json"), cj = read("tokenizer_config.json");
        const Json t = Parser(tj).parse();
        c = Parser(cj).parse();
        auto token_id = [&](const Json & v) {  // an id past the config's vocab_size is left out
            const double id = hf_number(v, "tokenizer.json id");
            if (id < 0 || id != std::floor(id)) throw std::runtime_error("hf: a token id in tokenizer.json is not a whole number");
            return id < double(vocab) ? size_t(id) : size_t(vocab);
        };
        for (const auto & [piece, id] : need(need(t, "model"), "vocab").obj)
            if (const size_t i = token_id(id); i < vocab) { tokens[i] = piece; types[i] = 1; }
        for (const auto & a : need(t, "added_tokens").arr) {
            const size_t i = token_id(need(a, "id"));
            if (i >= vocab) continue;
            tokens[i] = need(a, "content").str;
            const Json * sp = a.get("special");
            types[i] = sp && sp->kind == Json::Bool && sp->num != 0 ? 3 : 4;  // control : user-defined
        }
        for (const auto & m : need(need(t, "model"), "merges").arr) {
            if (m.kind == Json::String) merges.push_back(m.str);
            else if (m.kind == Json::Array && m.arr.size() == 2) merges.push_back(m.arr[0].str + " " + m.arr[1].str);
        }
        std::string bos_str;
        if (const Json * bv = c.get("bos_token")) {
            if (bv->kind == Json::String) bos_str = bv->str;
            else if (bv->kind == Json::Object && bv->get("content") && bv->get("content")->kind == Json::String)
                bos_str = bv->get("content")->str;
        }
        pp_adds_bos = post_processor_adds_bos(t.get("post_processor"), bos_str);
    } else {
        const std::string tt = read("tiktoken.model"), cj = read("tokenizer_config.json");
        c = Parser(cj).parse();
        parse_tiktoken(tt, vocab, tokens, types);
        if (const Json * atd = c.get("added_tokens_decoder"); atd && atd->kind == Json::Object) {
            for (const auto & [k, a] : atd->obj) {
                uint64_t id = 0;
                const auto [ptr, ec] = std::from_chars(k.data(), k.data() + k.size(), id);
                if (ec != std::errc{} || ptr != k.data() + k.size())
                    throw std::runtime_error("hf: invalid added_tokens_decoder id '" + k + "'");
                if (id >= vocab) continue;
                const Json * content = a.get("content");
                if (!content || content->kind != Json::String)
                    throw std::runtime_error("hf: non-string added_tokens_decoder content for id '" + k + "'");
                tokens[id] = content->str;
                const Json * sp = a.get("special");
                types[id] = sp && sp->kind == Json::Bool && sp->num != 0 ? 3 : 4;
            }
        }
        tiktoken_ranks = true;
    }
    std::map<std::string, size_t> ids;
    for (size_t i = 0; i < vocab; ++i) {
        if (tokens[i].empty() && types[i] == 5) tokens[i] = "[PAD" + std::to_string(i) + "]";
        ids.emplace(tokens[i], i);
    }
    f.kv["tokenizer.ggml.model"].str = "gpt2";
    f.kv["tokenizer.ggml.pre"].str = pre;
    f.kv["tokenizer.ggml.tokens"].strs = std::move(tokens);
    f.kv["tokenizer.ggml.token_type"].arr = std::move(types);
    f.kv["tokenizer.ggml.merges"].strs = std::move(merges);
    if (tiktoken_ranks) f.kv["tqllm.tokenizer.tiktoken_ranks"].num = 1;
    auto special = [&](const char * key, const char * gguf) {
        const Json * v = c.get(key);
        if (!v || (v->kind != Json::String && v->kind != Json::Object)) return;
        const std::string & s = v->kind == Json::String ? v->str : need(*v, "content").str;
        if (auto it = ids.find(s); it != ids.end()) f.kv[gguf].num = double(it->second);
    };
    special("eos_token", "tokenizer.ggml.eos_token_id");
    special("bos_token", "tokenizer.ggml.bos_token_id");
    special("pad_token", "tokenizer.ggml.padding_token_id");
    special("eot_token", "tokenizer.ggml.eot_token_id");
    special("eom_token", "tokenizer.ggml.eom_token_id");
    if (const Json * ab = c.get("add_bos_token")) {
        if (ab->kind == Json::Bool) {
            f.kv["tokenizer.ggml.add_bos_token"].num = ab->num != 0 ? 1.0 : 0.0;
        } else if (ab->kind == Json::Null) {
            f.kv["tokenizer.ggml.add_bos_token"].num = pp_adds_bos ? 1.0 : 0.0;
        }
    } else if (pp_adds_bos) {
        f.kv["tokenizer.ggml.add_bos_token"].num = 1.0;
    }
    if (hf_has_sidecar(dir_, fitq, "chat_template.jinja"))
        f.kv["tokenizer.chat_template"].str = read("chat_template.jinja");
    else if (const Json * ct = c.get("chat_template"); ct && ct->kind == Json::String)
        f.kv["tokenizer.chat_template"].str = ct->str;
}

void HfFolder::tekken_tokenizer(GgufFile & f, uint64_t vocab) const {
    if (vocab == 0 || vocab > (uint64_t(1) << 24))
        throw std::runtime_error("hf: tekken.json invalid vocab size");
    const std::string tj = hf_read_sidecar(dir_, nullptr, "tekken.json");
    const Json root = Parser(tj).parse();
    const Json * cfg = root.get("config");
    if (!cfg || cfg->kind != Json::Object) throw std::runtime_error("hf: tekken.json missing config");
    auto req_u64 = [](const Json & o, const char * k, uint64_t max_v) -> uint64_t {
        const Json * j = o.get(k);
        if (!j || j->kind != Json::Number || !std::isfinite(j->num) || j->num < 0.0 ||
            std::floor(j->num) != j->num || j->num > double(max_v))
            throw std::runtime_error(std::string("hf: tekken.json invalid integer '") + k + "'");
        return uint64_t(j->num);
    };
    uint64_t n_special = 1000u;
    if (const Json * ns = cfg->get("default_num_special_tokens")) {
        if (ns->kind != Json::Number || !std::isfinite(ns->num) || ns->num < 0.0 ||
            std::floor(ns->num) != ns->num || ns->num > double(vocab))
            throw std::runtime_error("hf: tekken.json invalid default_num_special_tokens");
        n_special = uint64_t(ns->num);
    }
    if (n_special > vocab)
        throw std::runtime_error("hf: tekken.json default_num_special_tokens exceeds vocab_size");
    const Json * pat = cfg->get("pattern");
    const std::string pattern = (pat && pat->kind == Json::String) ? pat->str : std::string();
    const bool is_num3 = pattern.find("\\p{N}{1,3}(?=(?:\\p{N}{3})*") != std::string::npos;

    std::vector<std::string> tokens(vocab);
    std::vector<double> types(vocab, 5);  // unused padding
    uint64_t unk_id = 0;
    uint64_t bos_id = vocab > 1 ? 1u : 0u;
    uint64_t eos_id = vocab > 2 ? 2u : 0u;
    uint64_t pad_id = vocab > 11 ? 11u : 0u;
    std::vector<uint8_t> seen(vocab, 0);
    if (const Json * sps = root.get("special_tokens"); sps && sps->kind == Json::Array) {
        for (const Json & sp : sps->arr) {
            if (sp.kind != Json::Object) throw std::runtime_error("hf: tekken.json special_token is not an object");
            const uint64_t rank = req_u64(sp, "rank", std::numeric_limits<uint32_t>::max());
            if (rank >= vocab) continue;
            if (rank >= n_special)
                throw std::runtime_error("hf: tekken.json special_token rank " + std::to_string(rank) +
                                         " overlaps normal vocabulary (default_num_special_tokens=" +
                                         std::to_string(n_special) + ")");
            if (seen[size_t(rank)])
                throw std::runtime_error("hf: tekken.json duplicate special_token rank " + std::to_string(rank));
            seen[size_t(rank)] = 1;
            const Json * ts = sp.get("token_str");
            if (!ts || ts->kind != Json::String) throw std::runtime_error("hf: tekken.json token_str is not a string");
            const std::string & tok_str = ts->str;
            tokens[size_t(rank)] = tok_str;
            if (tok_str == "<unk>") unk_id = rank;
            else if (tok_str == "<s>") bos_id = rank;
            else if (tok_str == "</s>") eos_id = rank;
            else if (tok_str == "<pad>") pad_id = rank;
            // Keep placeholder <SPECIAL_N> slots as unused padding (type 5) so encode() only scans active specials.
            if (tok_str.size() > 10 && tok_str.compare(0, 9, "<SPECIAL_") == 0 && tok_str.back() == '>') {
                types[size_t(rank)] = 5.0;
                continue;
            }
            const Json * ctrl = sp.get("is_control");
            types[size_t(rank)] = (ctrl && ctrl->kind == Json::Bool && ctrl->num == 0) ? 4.0 : 3.0;
        }
    }
    const Json * vlist = root.get("vocab");
    if (!vlist || vlist->kind != Json::Array) throw std::runtime_error("hf: tekken.json vocab is not an array");
    for (const Json & item : vlist->arr) {
        if (item.kind != Json::Object) throw std::runtime_error("hf: tekken.json vocab entry is not an object");
        const uint64_t rank = req_u64(item, "rank", std::numeric_limits<uint32_t>::max());
        if (rank >= vocab - n_special) continue;
        const uint64_t id = n_special + rank;
        if (seen[size_t(id)])
            throw std::runtime_error("hf: tekken.json duplicate vocab rank " + std::to_string(rank));
        seen[size_t(id)] = 1;
        const Json * tb = item.get("token_bytes");
        if (!tb || tb->kind != Json::String) throw std::runtime_error("hf: tekken.json token_bytes is not a string");
        tokens[size_t(id)] = bytes_to_gpt2_piece(decode_base64(tb->str));
        types[size_t(id)] = 1.0;
    }
    for (size_t i = 0; i < vocab; ++i) {
        if (tokens[i].empty() && types[i] == 5.0) tokens[i] = "<SPECIAL_" + std::to_string(i) + ">";
    }
    f.kv["tokenizer.ggml.model"].str = "gpt2";
    f.kv["tokenizer.ggml.pre"].str = is_num3 ? "tekken-num3" : "tekken";
    f.kv["tokenizer.ggml.tokens"].strs = std::move(tokens);
    f.kv["tokenizer.ggml.token_type"].arr = std::move(types);
    f.kv["tokenizer.ggml.merges"].strs = {};
    f.kv["tqllm.tokenizer.tiktoken_ranks"].num = 1;
    f.kv["tokenizer.ggml.unknown_token_id"].num = double(unk_id);
    f.kv["tokenizer.ggml.bos_token_id"].num = double(bos_id);
    f.kv["tokenizer.ggml.eos_token_id"].num = double(eos_id);
    f.kv["tokenizer.ggml.padding_token_id"].num = double(pad_id);
    f.kv["tokenizer.ggml.add_bos_token"].num = 1;
    f.kv["tokenizer.ggml.add_eos_token"].num = 0;
    if (hf_has_sidecar(dir_, nullptr, "chat_template.jinja")) {
        f.kv["tokenizer.chat_template"].str = hf_read_sidecar(dir_, nullptr, "chat_template.jinja");
    }
}

}  // namespace tqllm
