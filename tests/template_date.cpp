// Chat templates that write today's date (#518). Muse Glimmer 1.5's template does
//   {%- set current_date = current_date | default(strftime_now('%Y-%m-%d') ...) -%}
// and writes "Current date: <current_date>" into the system prompt, so with temperature 0 the same question can get
// another answer on another day. A current_date given through chat_template_kwargs (or --chat-template-kwargs) wins
// over the clock, and two renders with the same current_date give the same prompt. The small template below follows
// the same pattern; the test does not need the model file.
#include "jinja_template.hpp"

#include <cstdio>
#include <string>

namespace {

const char * kDateTemplate =
    "{%- set current_date = current_date | default(strftime_now('%Y-%m-%d') if strftime_now is defined else none) -%}\n"
    "{%- for m in messages -%}\n"
    "{%- if loop.first %}Current date: {{ current_date }}.\n{% endif -%}\n"
    "{{ m.role }}: {{ m.content }}\n"
    "{%- endfor -%}\n"
    "{%- if add_generation_prompt %}assistant:{% endif -%}\n";

const char * kPlainTemplate =
    "{%- for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor -%}"
    "{%- if add_generation_prompt %}assistant:{% endif -%}";

// prints a given current_date, but never falls back to the clock
const char * kGivenDateOnlyTemplate =
    "{%- for m in messages -%}\n"
    "{%- if loop.first %}Current date: {{ current_date }}.\n{% endif -%}\n"
    "{{ m.role }}: {{ m.content }}\n"
    "{%- endfor -%}\n"
    "{%- if add_generation_prompt %}assistant:{% endif -%}\n";

bool contains(const std::string & s, const std::string & t) { return s.find(t) != std::string::npos; }

}  // namespace

int main() {
    bool ok = true;
    auto check = [&](bool c, const char * name) {
        std::printf("%s %s\n", c ? "PASS" : "FAIL", name);
        if (!c) ok = false;
    };

    const tqserve::JinjaTemplate tpl(kDateTemplate);
    const tqllm::Json messages = tqllm::parse_json(R"([{"role":"user","content":"What day is it?"}])");
    const tqllm::Json fixed = tqllm::parse_json(R"({"current_date":"2001-02-03"})");
    const tqllm::Json other = tqllm::parse_json(R"({"current_date":"2004-05-06"})");

    // a given current_date wins over the clock
    const std::string a = tpl.render(messages, nullptr, true, &fixed);
    check(contains(a, "Current date: 2001-02-03."), "given_current_date_wins_over_clock");

    // two requests with the same current_date render the same prompt
    const std::string b = tpl.render(messages, nullptr, true, &fixed);
    check(a == b, "same_current_date_same_prompt");

    // another current_date gives another prompt, so the date really comes from the kwargs
    const std::string c = tpl.render(messages, nullptr, true, &other);
    check(contains(c, "Current date: 2004-05-06.") && c != a, "other_current_date_other_prompt");

    // without current_date the template writes the clock's date (YYYY-MM-DD), not the given one
    const std::string d = tpl.render(messages, nullptr, true, nullptr);
    const size_t at = d.find("Current date: ");
    bool clock_date = at != std::string::npos && d.size() >= at + 24 && d[at + 18] == '-' && d[at + 21] == '-';
    for (size_t i = at + 14; clock_date && i < at + 24; ++i)
        if (i != at + 18 && i != at + 21 && (d[i] < '0' || d[i] > '9')) clock_date = false;
    check(clock_date && !contains(d, "2001-02-03"), "no_current_date_uses_clock");

    // the start-up notice looks for current_date and the clock fallback (strftime_now) in the template source
    check(tqserve::template_uses_current_date(kDateTemplate), "detects_template_with_current_date");
    check(!tqserve::template_uses_current_date(kPlainTemplate), "ignores_template_without_current_date");
    check(!tqserve::template_uses_current_date(kGivenDateOnlyTemplate), "ignores_template_with_only_current_date");

    std::printf(ok ? "template date: PASS\n" : "template date: FAIL\n");
    return ok ? 0 : 1;
}
