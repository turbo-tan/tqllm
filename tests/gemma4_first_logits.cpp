// gemma4-first-logits: the Gemma 4 engine gives logprobs (Model::first_logits), which option-code readouts
// (tqserve "logprob_token_ids", tqGem decisions) need. Live: TQLLM_GEMMA4_GGUF names a Gemma 4 E2B / E4B GGUF, else skipped
// (77). Checks: right after spec_begin the full-vocabulary logits are there and their argmax is the greedy first token;
// once decoding moved on (a forward step) they are refused, never stale. 3.2.0 returned false (HTTP 500 on logprobs).
#include "tqllm/model.hpp"
#include "tqllm/tokenizer.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

int main() {
    const char * path = std::getenv("TQLLM_GEMMA4_GGUF");
    if (!path || !*path) { std::cout << "gemma4-first-logits: TQLLM_GEMMA4_GGUF not set, skipped\n"; return 77; }
    tqllm::Tokenizer tok;
    tok.load(path);
    tqllm::EngineOptions opt;
    tqllm::Model m(path, path, 2048, 1, opt);
    const auto prompt = tok.encode("<bos><|turn>user\nName a primary colour.<turn|>\n<|turn>model\n");
    int bad = 0;
    m.spec_begin(prompt, 4, 0);
    std::vector<float> lg;
    const bool have = m.first_logits(lg);
    m.spec_advance();  // emits the first token
    const uint32_t first = m.spec_tokens().empty() ? ~0u : m.spec_tokens()[0];
    const auto argmax = have ? uint32_t(std::max_element(lg.begin(), lg.end()) - lg.begin()) : ~0u;
    if (!have || lg.size() != m.vocab_size()) { std::cout << "FAIL: no full-vocabulary logits after spec_begin\n"; ++bad; }
    else if (argmax != first) { std::cout << "FAIL: argmax " << argmax << " != greedy first token " << first << "\n"; ++bad; }
    m.spec_advance();  // a forward step: logits_ now holds a later position
    std::vector<float> later;
    if (m.first_logits(later)) { std::cout << "FAIL: first_logits served after decoding moved on\n"; ++bad; }
    m.spec_finish();
    std::cout << (bad ? "gemma4-first-logits: FAILED\n" : "gemma4-first-logits: OK (first token " + std::to_string(first) + ")\n");
    return bad ? 1 : 0;
}
