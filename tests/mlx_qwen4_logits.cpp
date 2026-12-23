// Qwen4 logits dump (needs TQLLM_TEST_MODEL=<model folder>; skips without it): reads uint32 token ids from
// TQLLM_TEST_TOKENS, prefills all but the last TQLLM_TEST_TAIL (default 1024) in 2048-row chunks as the engine does,
// then writes the tail rows' logits as FP16 [tail, vocab] to TQLLM_TEST_OUT. TQLLM_TEST_QSA_FROM: --qsa-from (0 = off).
// TQLLM_TEST_STEP=N: the tail in forwards of N rows (1..16: the decode kernels) instead of one prefill chunk.
// TQLLM_TEST_CUTS=a,b,...: more chunk ends in the prefix, where a chat's messages would start.
#include "qwen4.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace mx = mlx::core;
using namespace tqllm::mlx_backend;

int main() {
    const char* path = std::getenv("TQLLM_TEST_MODEL");
    const char* tok_path = std::getenv("TQLLM_TEST_TOKENS");
    const char* out_path = std::getenv("TQLLM_TEST_OUT");
    if (!path || !tok_path || !out_path) { std::printf("QWEN4_LOGITS_SKIP (TQLLM_TEST_MODEL/TOKENS/OUT not set)\n"); return 0; }
    std::ifstream in(tok_path, std::ios::binary | std::ios::ate);
    const auto bytes = size_t(in.tellg());
    if (bytes % 4) { std::printf("token file size not a multiple of 4\n"); return 1; }
    std::vector<uint32_t> ids(bytes / 4);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(ids.data()), std::streamsize(bytes));
    const int tail = std::getenv("TQLLM_TEST_TAIL") ? std::atoi(std::getenv("TQLLM_TEST_TAIL")) : 1024;
    const int n = int(ids.size());
    if (tail < 1 || tail >= n) { std::printf("bad tail\n"); return 1; }
    Qwen4 model(path, n + 64);
    if (const char* q = std::getenv("TQLLM_TEST_QSA_FROM")) model.qsa_from(std::atoi(q));
    model.reserve_kv(n + 16);
    const int pre = n - tail;
    std::vector<int> cuts;
    if (const char* c = std::getenv("TQLLM_TEST_CUTS"))
        for (std::stringstream in(c); in.good();) { std::string v; std::getline(in, v, ','); cuts.push_back(std::stoi(v)); }
    for (int at = 0, take; at < pre; at += take) {
        take = std::min(2048, pre - at);
        for (const int c : cuts) if (c > at) take = std::min(take, c - at);
        if (at + take < pre)
            model.prefetch_next(std::span<const uint32_t>(ids).subspan(size_t(at + take), size_t(std::min(2048, pre - at - take))));
        mx::eval(model.forward(std::span<const uint32_t>(ids).subspan(size_t(at), size_t(take))));
    }
    const int step = std::getenv("TQLLM_TEST_STEP") ? std::atoi(std::getenv("TQLLM_TEST_STEP")) : tail;
    if (step < 1) { std::printf("bad step\n"); return 1; }
    std::vector<mx::array> parts;
    for (int at = pre; at < n; at += step) {
        const int take = std::min(step, n - at);
        parts.push_back(mx::astype(mx::reshape(model.forward(std::span<const uint32_t>(ids).subspan(size_t(at), size_t(take)), true), {take, -1}), mx::float16));
        mx::eval(parts.back());
    }
    auto logits = mx::concatenate(parts, 0);
    mx::eval(logits);
    std::ofstream out(out_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(logits.data<mx::float16_t>()), std::streamsize(logits.nbytes()));
    std::printf("QWEN4_LOGITS tokens=%d tail=%d vocab=%d qsa_from=%s out=%s\n", n, tail, int(logits.shape(1)),
                std::getenv("TQLLM_TEST_QSA_FROM") ? std::getenv("TQLLM_TEST_QSA_FROM") : "default", out_path);
    return 0;
}
