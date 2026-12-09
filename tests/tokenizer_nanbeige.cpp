// Nanbeige tokenizer (Llama-style BPE, Metaspace, byte fallback): ids must equal the HF tokenizers ids in
// tests/data/nanbeige_tok_golden.tsv (ids, TAB, escaped text). Needs the HF folder in TQLLM_NANBEIGE_HF; skipped without it.
#include "tqllm/tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::string unescape(const std::string & s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] != '\\' || i + 1 == s.size()) { o.push_back(s[i]); continue; }
        const char c = s[++i];
        o.push_back(c == 'n' ? '\n' : c == 't' ? '\t' : c);
    }
    return o;
}

int main(int argc, char ** argv) {
    const char * dir = std::getenv("TQLLM_NANBEIGE_HF");
    if (!dir || !*dir) { std::puts("skipped: TQLLM_NANBEIGE_HF not set"); return 77; }
    tqllm::Tokenizer tok;
    tok.load(dir);
    std::ifstream in(argc > 1 ? argv[1] : "tests/data/nanbeige_tok_golden.tsv");
    if (!in) { std::puts("cannot open golden file"); return 1; }
    int failures = 0, n = 0;
    for (std::string line; std::getline(in, line);) {
        const auto tab = line.find('\t');
        std::istringstream ids(line.substr(0, tab));
        std::vector<uint32_t> want;
        for (uint32_t v; ids >> v;) want.push_back(v);
        const std::string text = unescape(line.substr(tab + 1));
        const auto got = tok.encode(text);
        const bool ok = got == want;
        std::printf("%-3d %s\n", n++, ok ? "ok" : "FAIL");
        if (!ok) {
            ++failures;
            std::printf("  text: %s\n  want:", line.substr(tab + 1).c_str());
            for (auto v : want) std::printf(" %u", v);
            std::printf("\n  got: ");
            for (auto v : got) std::printf(" %u", v);
            std::puts("");
        }
        if (text.find("<|") == std::string::npos && tok.decode(got) != text && tok.decode(got) != " " + text) {  // HF Strip drops the one leading space
            std::printf("  decode mismatch for %d: \"%s\"\n", n - 1, tok.decode(got).c_str());
            ++failures;
        }
    }
    std::printf("tokenizer_nanbeige: %s\n", failures ? "FAIL" : "ok");
    return failures ? 1 : 0;
}
