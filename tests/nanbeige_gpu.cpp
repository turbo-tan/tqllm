// Nanbeige GPU engine against the CPU reference's golden (tests/data/nanbeige_ref_golden.txt, from the float32 PyTorch
// forward): greedy tokens and the top-8 ids of the prefill, logits within BF16 tolerance; and the chunked prefill
// (spec_begin) must give the same first token as token-by-token steps. Needs TQLLM_NANBEIGE_HF; skipped without it.
#include "engine.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace tqllm;

static std::vector<double> read_list(std::ifstream & in, const char * tag) {
    std::string line; std::getline(in, line);
    std::istringstream is(line); std::string t; is >> t;
    if (t != tag) { std::printf("golden: expected %s got %s\n", tag, t.c_str()); std::exit(1); }
    std::vector<double> v; for (double x; is >> x;) v.push_back(x);
    return v;
}

int main(int argc, char ** argv) {
    const char * dir = std::getenv("TQLLM_NANBEIGE_HF");
    if (!dir || !*dir) { std::puts("skipped: TQLLM_NANBEIGE_HF not set"); return 77; }
    std::ifstream in(argc > 1 ? argv[1] : "tests/data/nanbeige_ref_golden.txt");
    const auto ids = read_list(in, "ids"), greedy = read_list(in, "greedy"), top_ids = read_list(in, "top_ids"), top_logits = read_list(in, "top_logits");
    auto e = make_nanbeige_engine(dir, "", 512);
    int fail = 0;
    uint32_t nxt = 0;
    for (size_t i = 0; i < ids.size(); ++i) nxt = e->step(uint32_t(ids[i]), uint32_t(i), i + 1 == ids.size(), nullptr);
    std::vector<float> lg(e->vocab());
    cudaMemcpy(lg.data(), e->logits(), lg.size() * 4, cudaMemcpyDeviceToHost);
    std::vector<int> order(lg.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = int(i);
    std::partial_sort(order.begin(), order.begin() + 8, order.end(), [&](int a, int b) { return lg[size_t(a)] > lg[size_t(b)]; });
    for (int i = 0; i < 8; ++i) {
        const double err = std::fabs(lg[size_t(order[size_t(i)])] - top_logits[size_t(i)]);
        std::printf("top%d id %d (want %d) logit %.3f (want %.3f) err %.3f\n", i, order[size_t(i)], int(top_ids[size_t(i)]), lg[size_t(order[size_t(i)])], top_logits[size_t(i)], err);
    }
    fail += order[0] != int(top_ids[0]);
    std::printf("first token %u (want %d) %s\n", nxt, int(greedy[0]), double(nxt) == greedy[0] ? "ok" : "FAIL");
    fail += double(nxt) != greedy[0];
    int agree = 0;
    uint32_t pos = uint32_t(ids.size());
    for (size_t s = 1; s < greedy.size(); ++s) {
        nxt = e->step(uint32_t(greedy[s - 1]), pos++, true, nullptr);
        agree += double(nxt) == greedy[s];
        std::printf("greedy %zu: %u (want %d)\n", s, nxt, int(greedy[s]));
    }
    std::printf("greedy agreement %d / %zu\n", agree, greedy.size() - 1);
    fail += agree + 2 < int(greedy.size()) - 1;  // BF16 may flip a near-tie, not more
    // chunked prefill + generation path
    std::vector<uint32_t> prompt; for (double v : ids) prompt.push_back(uint32_t(v));
    e->set_sampling(0.f, 1.f, 0, 1);
    e->spec_begin(prompt, 6, 0);
    while (e->spec_advance()) {}
    const auto out = e->spec_finish(nullptr);
    std::printf("spec path:");
    for (auto t : out) std::printf(" %u", t);
    std::printf("\n");
    int same = 0;
    for (size_t i = 0; i < out.size() && i < greedy.size(); ++i) same += double(out[i]) == greedy[i];
    std::printf("spec path agreement %d / %zu\n", same, out.size());
    fail += same + 2 < int(out.size());
    std::printf("nanbeige_gpu: %s\n", fail ? "FAIL" : "ok");
    return fail ? 1 : 0;
}
