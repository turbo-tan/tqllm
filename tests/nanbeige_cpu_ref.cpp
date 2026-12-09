// Nanbeige CPU reference (src/models/nanbeige/nanbeige4/nanbeige_cpu.cpp) against a float32 PyTorch forward of the same
// checkpoint (tests/nanbeige_torch_ref.py): the prefill's top-8 logits and nine greedy tokens must match.
// Needs the HF folder in TQLLM_NANBEIGE_HF; skipped without it.
#include "nanbeige_cpu.hpp"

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
    const GgufFile f = gguf_open(dir);
    NanbeigeCpu m(f);
    int fail = 0;
    std::vector<float> lg;
    for (double t : ids) lg = m.step(uint32_t(t));
    std::vector<int> order(lg.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = int(i);
    std::partial_sort(order.begin(), order.begin() + 8, order.end(), [&](int a, int b) { return lg[size_t(a)] > lg[size_t(b)]; });
    for (int i = 0; i < 8; ++i) {
        const bool idok = order[size_t(i)] == int(top_ids[size_t(i)]);
        const double err = std::fabs(lg[size_t(order[size_t(i)])] - top_logits[size_t(i)]);
        std::printf("top%d id %d (want %d) logit %.4f (want %.4f) err %.5f %s\n", i, order[size_t(i)], int(top_ids[size_t(i)]), lg[size_t(order[size_t(i)])], top_logits[size_t(i)], err, idok && err < 5e-3 ? "ok" : "FAIL");
        fail += !(idok && err < 5e-3);
    }
    for (size_t s = 0; s < greedy.size(); ++s) {
        const uint32_t nxt = uint32_t(std::max_element(lg.begin(), lg.end()) - lg.begin());
        const bool ok = double(nxt) == greedy[s];
        std::printf("greedy %zu: %u (want %d) %s\n", s, nxt, int(greedy[s]), ok ? "ok" : "FAIL");
        fail += !ok;
        if (s + 1 < greedy.size()) lg = m.step(nxt);
    }
    std::printf("nanbeige_cpu_ref: %s\n", fail ? "FAIL" : "ok");
    return fail ? 1 : 0;
}
