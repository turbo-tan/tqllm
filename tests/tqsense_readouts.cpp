// tqSense readouts request / response (tools/serve/readouts.hpp): positions and candidate ids parse and validate against the
// prompt, a list of prompts keeps one readout list per prompt, and the response lists each position's log-probs in order.
#include "tools/serve/readouts.hpp"

#include <cstdio>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    using tqserve::Readout;
    std::string err;
    std::vector<Readout> ro;
    auto j = tqllm::parse_json(R"([{"pos": 3, "ids": [32, 33]}, {"pos": 0, "ids": []}])");
    CHECK(tqserve::parse_readouts(j, 4, ro, err));
    CHECK(ro.size() == 2 && ro[0].pos == 3 && ro[0].ids == (std::vector<uint32_t>{32, 33}) && ro[1].pos == 0 && ro[1].ids.empty());
    CHECK(!tqserve::parse_readouts(j, 3, ro, err) && err.find("outside") != std::string::npos);  // pos 3 of a 3-token prompt
    CHECK(tqserve::parse_readouts(j, 0, ro, err));                                                // size unknown (text prompt)
    for (const char * bad : {R"([])", R"({})", R"([{"pos": -1, "ids": [1]}])", R"([{"pos": 1.5, "ids": [1]}])",
                             R"([{"pos": 1}])", R"([{"pos": 1, "ids": [1.5]}])", R"([3])"})
        CHECK(!tqserve::parse_readouts(tqllm::parse_json(bad), 8, ro, err));

    std::vector<std::vector<uint32_t>> prompts;
    std::vector<std::vector<Readout>> per;
    auto p = tqllm::parse_json(R"([[1, 2, 3], [4, 5]])");
    auto r = tqllm::parse_json(R"([[{"pos": 2, "ids": [7]}], [{"pos": 1, "ids": [8, 9]}, {"pos": 0, "ids": [9]}]])");
    CHECK(tqserve::parse_readout_batch(p, &r, prompts, per, err));
    CHECK(prompts.size() == 2 && prompts[1] == (std::vector<uint32_t>{4, 5}) && per.size() == 2 && per[1].size() == 2 && per[1][0].ids[1] == 9);
    auto r_short = tqllm::parse_json(R"([[{"pos": 2, "ids": [7]}]])");
    CHECK(!tqserve::parse_readout_batch(p, &r_short, prompts, per, err));  // one list per prompt
    auto r_out = tqllm::parse_json(R"([[{"pos": 2, "ids": [7]}], [{"pos": 2, "ids": [8]}]])");
    CHECK(!tqserve::parse_readout_batch(p, &r_out, prompts, per, err));    // pos 2 of the 2-token second prompt
    CHECK(tqserve::parse_readout_batch(p, nullptr, prompts, per, err) && per.size() == 2 && per[0].empty());
    CHECK(!tqserve::parse_readout_batch(tqllm::parse_json(R"([[1], []])"), nullptr, prompts, per, err));

    std::string out;
    tqserve::readouts_json(out, {Readout{5, {32, 33}}, Readout{9, {34}}}, {{-0.25, -1.5}, {-3}});
    CHECK(out == R"("readouts":[{"pos":5,"logprobs":[{"id":32,"logprob":-0.25},{"id":33,"logprob":-1.5}]},)"
                 R"({"pos":9,"logprobs":[{"id":34,"logprob":-3}]}],)");
    auto back = tqllm::parse_json("{" + out.substr(0, out.size() - 1) + "}");
    CHECK(back.get("readouts") && back.get("readouts")->arr.size() == 2);
    std::printf("tqsense readouts request/response: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
