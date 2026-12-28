// Expert banks of the trellis formats (FNT, TQT): the layout the bank asks for, and load_into() against load(). Host only.
#include "stacked_experts.hpp"
#include "weight_format.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <random>
#include <vector>

using namespace tqllm;

static int failures = 0;
static void expect(bool ok, const char * format, const char * what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s: %s\n", format, what);
    ++failures;
}

static void check_type(uint32_t type, int group, size_t group_bytes) {
    const WeightFormat * f = expert_weight_format(type);
    if (!f) { expect(false, "type", "no expert format"); return; }
    const int rows = 6, cols = 2 * group, experts = 3;
    GgufTensor t;
    t.type = type;
    t.ne = {uint64_t(cols), uint64_t(rows), uint64_t(experts)};
    const size_t slice = size_t(rows) * 2 * group_bytes;
    t.bytes = slice * experts;

    const WeightFormat * wf = nullptr;
    size_t stride = 0, aux = 0;
    expect(expert_proj_layout(t, wf, stride, aux), f->name(), "expert_proj_layout refuses the tensor");
    expect(stride + aux == slice && aux == size_t(rows) * 2 * 2, f->name(), "bank bytes differ from the file's");

    expect(f->has_expert_gemm(), f->name(), "no grouped prefill product");

    std::mt19937 rng(type);
    std::vector<char> raw(slice);
    for (char & c : raw) c = char(rng() & 255);
    std::list<std::vector<char>> kept;
    const Mat m = f->load(raw, rows, cols, [&](const void * p, size_t n) -> const void * {
        kept.emplace_back(static_cast<const char *>(p), static_cast<const char *>(p) + n);
        return kept.back().data();
    }, nullptr);

    const size_t w_bytes = size_t(rows) * f->row_bytes(cols), a_bytes = size_t(rows) * f->aux_row_bytes(cols);
    std::vector<char> w(w_bytes), a(a_bytes);
    Mat out;
    expect(f->has_load_into() && f->load_into(raw.data(), raw.size(), rows, cols, w.data(), w.size(), a.data(), a.size(), out),
           f->name(), "load_into refuses the slice");
    expect(std::memcmp(w.data(), m.p, w_bytes) == 0 && std::memcmp(a.data(), m.aux, a_bytes) == 0, f->name(), "load_into differs from load");
    expect(out.p == w.data() && out.aux == a.data() && out.type == m.type && out.rows == rows && out.cols == cols && out.fmt == f,
           f->name(), "load_into returns the wrong matrix");

    std::vector<char> w2(w_bytes), a2(a_bytes);
    bool halves = f->has_row_split_load_into();
    for (size_t h = 0; h < 2; ++h)
        halves = halves && f->load_into(raw.data() + h * slice / 2, slice / 2, rows / 2, cols, w2.data() + h * w_bytes / 2, w_bytes / 2,
                                        a2.data() + h * a_bytes / 2, a_bytes / 2, out);
    expect(halves && w2 == w && a2 == a, f->name(), "two half loads differ from one");

    expect(!f->load_into(raw.data(), raw.size() - 1, rows, cols, w.data(), w.size(), a.data(), a.size(), out), f->name(), "short input accepted");
    expect(!f->load_into(raw.data(), raw.size(), rows, cols, w.data(), w.size() - 1, a.data(), a.size(), out), f->name(), "short bank accepted");
    expect(!f->load_into(raw.data(), raw.size(), rows, cols, w.data(), w.size(), a.data(), a.size() - 1, out), f->name(), "short scale bank accepted");

    t.ne[0] = uint64_t(cols + group / 2);  // a row that ends inside a group
    expect(!expert_proj_layout(t, wf, stride, aux), f->name(), "a row length that is no multiple of the group is accepted");
}

int main() {
    for (uint32_t k = 4; k <= 7; ++k) {
        check_type(GGML_FNT4 + k - 4, 640, 2 + 40 * k);
        check_type(GGML_FNT4X + k - 4, 640, 2 + 40 * k);
        check_type(GGML_FNT4G512 + k - 4, 512, 2 + 32 * k);
    }
    check_type(GGML_FNT8G512, 512, 2 + 32 * 8);
    for (uint32_t k = 2; k <= 5; ++k) check_type(GGML_FNT2G768 + k - 2, 768, 2 + 48 * k);
    check_type(GGML_TQT2, 128, 34);
    check_type(GGML_TQT3, 128, 50);
    check_type(GGML_TQT, 128, 66);
    if (failures) return 1;
    std::puts("expert load_into: OK");
}
