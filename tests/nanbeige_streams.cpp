// The forked Nanbeige decode step (nanbeige_product_stream) without a GPU: the step's kernels are recorded as reads and writes
// with the order that streams and events give them, as a captured graph has it. Two kernels that touch the same buffer, one of
// them writing, must be ordered. On V100 the BF16 model runs k, v and q through one FP16 input and one FP16 output buffer: the
// conversions ran on the side streams, cuBLAS on the main one, and nothing put a conversion after its product.
#include "nanbeige_streams.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {
template <class T> T handle(uintptr_t v) { return reinterpret_cast<T>(v); }
const cudaStream_t kMain = handle<cudaStream_t>(1), kSide0 = handle<cudaStream_t>(2), kSide1 = handle<cudaStream_t>(3);

struct Kernel { std::string name, writes; std::vector<std::string> reads; std::set<int> after; };
struct Step {
    std::vector<Kernel> kernels;
    std::map<cudaStream_t, std::set<int>> stream;  // everything that is over before the stream's next kernel starts
    void launch(cudaStream_t s, const char * name, std::vector<std::string> reads, std::string writes) {
        kernels.push_back({name, std::move(writes), std::move(reads), stream[s]});
        stream[s].insert(int(kernels.size()) - 1);
    }
    void wait(cudaStream_t s, const std::set<int> & event) { stream[s].insert(event.begin(), event.end()); }
    int unordered() const {
        int bad = 0;
        for (size_t b = 0; b < kernels.size(); ++b)
            for (size_t a = 0; a < b; ++a) {
                const Kernel & x = kernels[a], & y = kernels[b];
                const auto uses = [](const Kernel & k, const std::string & buf) {
                    return k.writes == buf || std::count(k.reads.begin(), k.reads.end(), buf) > 0;
                };
                if (y.after.count(int(a)) || !(uses(y, x.writes) || uses(x, y.writes))) continue;
                ++bad;
                std::printf("  no order between %s and %s\n", x.name.c_str(), y.name.c_str());
            }
        return bad;
    }
};

enum class Path { OwnKernel, Fp16 };  // TQT matvec; FP16 weights through cuBLAS (linear() in nanbeige_engine.cpp)

void product(Step & g, Path p, const std::string & out, cudaStream_t side) {
    const cudaStream_t s = tqllm::nanbeige_product_stream(p == Path::OwnKernel, kMain, side);
    if (p == Path::OwnKernel) { g.launch(s, "matvec", {"input"}, out); return; }
    g.launch(s, "to FP16", {"input"}, "in16");
    g.launch(kMain, "cuBLAS", {"in16"}, "out16");
    g.launch(s, "to BF16", {"out16"}, out);
}

Step forked_step(Path p) {  // body() with forked(): k and v beside q, then up beside gate
    Step g;
    g.launch(kMain, "norm", {}, "input");
    const auto start = g.stream[kMain];
    g.wait(kSide0, start); g.wait(kSide1, start);
    product(g, p, "k", kSide0); product(g, p, "v", kSide1);
    const auto k = g.stream[kSide0], v = g.stream[kSide1];
    product(g, p, "q", nullptr);
    g.wait(kMain, k); g.wait(kMain, v);
    g.launch(kMain, "attention", {"q", "k", "v"}, "input");
    g.wait(kSide0, g.stream[kMain]);
    product(g, p, "up", kSide0);
    const auto up = g.stream[kSide0];
    product(g, p, "gate", nullptr);
    g.wait(kMain, up);
    g.launch(kMain, "swiglu", {"gate", "up"}, "mlp");
    return g;
}

int failures = 0;
void check(bool ok, const char * what) { if (!ok) { std::printf("FAIL: %s\n", what); ++failures; } }
}  // namespace

int main() {
    check(forked_step(Path::Fp16).unordered() == 0, "FP16 products share their buffers in order");
    const Step tqt = forked_step(Path::OwnKernel);
    check(tqt.unordered() == 0, "TQT products are ordered");
    check(!tqt.kernels[2].after.count(1) && !tqt.kernels[3].after.count(2), "TQT k, v and q still run side by side");
    std::puts(failures ? "nanbeige-streams: FAIL" : "nanbeige-streams: PASS");
    return failures ? 1 : 0;
}
