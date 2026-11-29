// GLM-5.3-Flash chat template (tests/template/glm53_chat_template.jinja, the GGUF's tokenizer.chat_template): it ends
// every generation prompt with <|assistant|><think> and has no enable_thinking, so with thinking off (--reasoning off,
// chat_template_kwargs.enable_thinking false) the server closes the block, as the template writes a turn without
// reasoning (<think></think>): the reply is the answer. Thinking on keeps the open block; the Qwen template, which closes
// the block itself, gets nothing added.
#include "jinja_template.hpp"
#include "session.hpp"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>

int main(int argc, char ** argv) {
    bool ok = true;
    auto check = [&](bool c, const char * what) { if (!c) { std::printf("FAIL: %s\n", what); ok = false; } };
    auto ends = [](const std::string & s, const std::string & t) { return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0; };
    auto load = [](const char * path) {
        std::ifstream f(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    };
    if (argc < 3) { std::printf("usage: test-glm-think-off GLM_TEMPLATE QWEN_TEMPLATE\n"); return 2; }
    const char * msg = R"({"messages":[{"role":"user","content":"hi"}])";
    const std::string off_kw = std::string(msg) + R"(,"chat_template_kwargs":{"enable_thinking":false}})";
    const std::string on_body = std::string(msg) + "}";
    {
        auto tpl = std::make_shared<tqserve::JinjaTemplate>(load(argv[1]));
        const tqserve::PromptRenderer render = [tpl](const tqllm::Json & m, const tqllm::Json * t, const tqllm::Json & kw) { return tpl->render(m, t, true, &kw); };
        const auto on = tqserve::parse_request(on_body, 64, "", true, true, "xhigh", &render);
        check(on.ok && on.thinking && ends(on.prompt_text, "<|assistant|><think>"), "GLM, thinking on: the prompt leaves the thinking block open");
        const auto off = tqserve::parse_request(off_kw, 64, "", true, true, "xhigh", &render);
        check(off.ok && !off.thinking && ends(off.prompt_text, "<|assistant|><think></think>"), "GLM, enable_thinking false: the block is closed");
        const auto off_srv = tqserve::parse_request(on_body, 64, "", true, false, "xhigh", &render);
        check(off_srv.ok && ends(off_srv.prompt_text, "<|assistant|><think></think>"), "GLM, --reasoning off: the block is closed");
    }
    {
        auto tpl = std::make_shared<tqserve::JinjaTemplate>(load(argv[2]));
        const tqserve::PromptRenderer render = [tpl](const tqllm::Json & m, const tqllm::Json * t, const tqllm::Json & kw) { return tpl->render(m, t, true, &kw); };
        const auto off = tqserve::parse_request(off_kw, 64, "", true, true, "xhigh", &render);
        check(off.ok && ends(off.prompt_text, "</think>\n\n") && !ends(off.prompt_text, "</think>\n\n</think>"), "Qwen, thinking off: the template's own closed block, nothing added");
    }
    std::printf(ok ? "glm think off: PASS\n" : "glm think off: FAIL\n");
    return ok ? 0 : 1;
}
