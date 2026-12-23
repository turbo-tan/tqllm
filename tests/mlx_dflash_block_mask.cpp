// The draft block's attention mask (dflash_block_mask.hpp). A causal draft (`is_causal` in its config.json) used to run
// with the whole block visible to every row: the Qwen4 drafts were accepted less for it.
#include "dflash_block_mask.hpp"
#include <cstdio>

namespace mx = mlx::core;
using namespace tqllm::mlx_backend;
int main() {
    int failures = 0;
    auto expect = [&](bool ok, const char* what) { if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); ++failures; } };
    auto config = [](const std::string& s) { return tqllm::Parser(s).parse(); };
    expect(dflash_block_causal(config(R"({"is_causal": true})")), "is_causal true");
    expect(!dflash_block_causal(config(R"({"is_causal": false})")), "is_causal false");
    expect(!dflash_block_causal(config(R"({"hidden_size": 8})")), "a config without the field sees the whole block");
    expect(!dflash_block_mask(8, 100, false, std::nullopt), "no mask when every key is visible");
    for (const bool causal : {true, false}) {
        for (const int filled : {-1, 0, 5, 11}) {
            const int rows = 8, bound = 11;
            const auto m = dflash_block_mask(rows, bound, causal, filled < 0 ? std::nullopt : std::optional(mx::array(filled, mx::int32)));
            if (!causal && filled < 0) continue;
            if (!m || m->shape() != mx::Shape{1, 1, rows, rows + bound}) { expect(false, "mask shape"); continue; }
            auto host = mx::contiguous(*m);
            mx::eval(host);
            const bool* v = host.data<bool>();
            for (int r = 0; r < rows; ++r) {
                for (int k = 0; k < rows + bound; ++k) {
                    const bool want = k < rows ? (!causal || k <= r) : (filled < 0 || k - rows < filled);
                    expect(v[r * (rows + bound) + k] == want, "mask value");
                }
            }
        }
    }
    std::printf(failures ? "DFLASH_BLOCK_MASK_FAIL\n" : "DFLASH_BLOCK_MASK_PASS\n");
    return failures ? 1 : 0;
}
