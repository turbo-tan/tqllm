// contig_rc (src/backends/metal/contig_rc.hpp) must give a kernel that reads its input linearly the same values as
// mx::contiguous for every layout, and must only skip the Contiguous node when the input is provably row contiguous.
#include "contig_rc.hpp"
#include <mlx/mlx.h>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace mx = mlx::core;
using tqllm::mlx_backend::contig_rc;

static int fails = 0;

// A kernel that copies its input by linear index and trusts the caller for layout (ensure_row_contiguous=false).
static mx::array linear_copy(const mx::array& x) {
    static auto k32 = mx::fast::metal_kernel("contig_rc_copy_f32", {"x"}, {"y"},
                                             "uint i = thread_position_in_grid.x; y[i] = x[i];", "", false);
    static auto k16 = mx::fast::metal_kernel("contig_rc_copy_f16", {"x"}, {"y"},
                                             "uint i = thread_position_in_grid.x; y[i] = x[i];", "", false);
    auto& k = x.dtype() == mx::float16 ? k16 : k32;
    return k({x}, {x.shape()}, {x.dtype()}, {int(x.size()), 1, 1}, {32, 1, 1}, {}, std::nullopt, false, {})[0];
}

static mx::array producer(const mx::array& x) {  // a lazy CustomKernel output: fresh row-major allocation
    return linear_copy(mx::contiguous(x));
}

static void check(const std::string& name, const std::function<mx::array()>& make, bool expect_skip) {
    auto a = make();
    auto ref = linear_copy(mx::contiguous(a));
    auto b = make();
    auto c = contig_rc(b);
    const bool skipped = c.id() == b.id();
    auto got = linear_copy(c);
    const bool same = mx::array_equal(ref, got).item<bool>();
    const bool ok = same && skipped == expect_skip;
    if (!ok) ++fails;
    std::printf("%-44s %s (values %s, node %s, expected %s)\n", name.c_str(), ok ? "ok" : "FAIL",
                same ? "match" : "DIFFER", skipped ? "skipped" : "kept", expect_skip ? "skipped" : "kept");
}

int main() {
    auto base = mx::reshape(mx::arange(0, 6 * 8 * 4, mx::float32), {6, 8, 4});
    mx::eval(base);
    // Already-evaluated layouts: flags are final.
    check("evaluated row-major", [&] { return base; }, true);
    check("evaluated slice at nonzero offset", [&] {
        auto v = mx::slice(base, {2, 0, 0}, {5, 8, 4}); mx::eval(v); return v; }, true);
    check("evaluated transpose", [&] { auto v = mx::transpose(base, {2, 1, 0}); mx::eval(v); return v; }, false);
    check("evaluated strided slice", [&] {
        auto v = mx::slice(base, {0, 0, 0}, {6, 8, 4}, {1, 2, 1}); mx::eval(v); return v; }, false);
    check("evaluated broadcast", [&] {
        auto v = mx::broadcast_to(mx::slice(base, {0, 0, 0}, {1, 8, 4}), {6, 8, 4}); mx::eval(v); return v; }, false);
    // Lazy producers.
    check("lazy CustomKernel output", [&] { return producer(base); }, true);
    check("lazy Concatenate", [&] { return mx::concatenate({base, base}, 0); }, true);
    check("lazy Contiguous row-major", [&] { return mx::contiguous(mx::transpose(base, {2, 1, 0})); }, true);
    check("lazy Contiguous allow_col_major", [&] {
        return mx::contiguous(mx::transpose(base, {2, 1, 0}), true); }, false);
    check("lazy Reshape of kernel output", [&] { return mx::reshape(producer(base), {48, 4}); }, true);
    check("lazy AsType of kernel output", [&] { return mx::astype(producer(base), mx::float16); }, true);
    check("lazy AsType f32 of kernel output", [&] {
        return mx::astype(mx::astype(producer(base), mx::float16), mx::float32); }, true);
    check("lazy Reshape of transpose", [&] { return mx::reshape(mx::transpose(base, {2, 1, 0}), {4, 48}); }, false);
    check("lazy AsType of transpose", [&] { return mx::astype(mx::transpose(base, {2, 1, 0}), mx::float16); }, false);
    check("lazy slice of kernel output", [&] {
        return mx::slice(producer(base), {0, 0, 1}, {6, 8, 3}); }, false);
    check("lazy broadcast singleton", [&] {
        return mx::broadcast_to(mx::reshape(producer(base), {1, 6, 8, 4}), {2, 6, 8, 4}); }, false);
    check("lazy expand_dims of kernel output", [&] { return mx::expand_dims(producer(base), 1); }, false);
    std::printf("%s\n", fails ? "contig_rc: FAIL" : "contig_rc: ok");
    return fails ? 1 : 0;
}
